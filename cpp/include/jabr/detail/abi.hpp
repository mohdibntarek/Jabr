#ifndef JABR_CPP_DETAIL_ABI_HPP
#define JABR_CPP_DETAIL_ABI_HPP

// Low-level C ABI declarations, dynamic loading and automatic Zig build for
// the header-only C++ wrapper. Mirrors native/include/jabr.h (ABI version 4).

#include <algorithm>
#include <array>
#include <cctype>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#include <windows.h>
// After windows.h: the owner check in require_trusted.
#include <aclapi.h>
#include <sddl.h>
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif
#else
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <grp.h>
#include <pwd.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace jabr {

enum class Status : int {
    Ok = 0,
    OutOfMemory = 1,
    DimensionMismatch = 2,
    InvalidThreadCount = 3,
    InvalidArgument = 4,
    Singular = 5,
    NotPositiveDefinite = 6,
    NoConvergence = 7,
};

inline const char* status_name(Status s) noexcept {
    switch (s) {
    case Status::Ok:
        return "ok";
    case Status::OutOfMemory:
        return "out of memory";
    case Status::DimensionMismatch:
        return "dimension mismatch";
    case Status::InvalidThreadCount:
        return "invalid thread count";
    case Status::InvalidArgument:
        return "invalid argument";
    case Status::Singular:
        return "singular matrix";
    case Status::NotPositiveDefinite:
        return "matrix is not positive definite";
    case Status::NoConvergence:
        return "iteration did not converge";
    }
    return "unknown status";
}

class Error : public std::runtime_error {
  public:
    Error(const char* op_, Status status_, std::size_t info_, const std::string& msg)
        : std::runtime_error(make_message(op_, status_, info_, msg)), op_(op_), status_(status_),
          info_(info_) {}
    const char* op() const noexcept { return op_; }
    Status status() const noexcept { return status_; }
    std::size_t info() const noexcept { return info_; }
    bool is_singular() const noexcept { return status_ == Status::Singular; }
    bool is_not_positive_definite() const noexcept {
        return status_ == Status::NotPositiveDefinite;
    }
    bool is_no_convergence() const noexcept { return status_ == Status::NoConvergence; }

  private:
    static std::string make_message(const char* op, Status status, std::size_t info,
                                    const std::string& msg) {
        std::ostringstream os;
        os << "jabr." << (op ? op : "?") << ": " << status_name(status);
        if (info != 0) {
            // For NoConvergence the info value is not a pivot.
            if (status == Status::NoConvergence)
                os << " (info " << info << ")";
            else
                os << " at pivot " << info;
        }
        if (!msg.empty())
            os << ": " << msg;
        return os.str();
    }
    const char* op_;
    Status status_;
    std::size_t info_;
};

namespace detail {

constexpr int ABI_VERSION = 4;
constexpr int ROW_MAJOR = 0;
constexpr int COL_MAJOR = 1;
constexpr int OP_N = 0;
constexpr int OP_T = 1;
constexpr int OP_J = 2;
constexpr int OP_C = 3;

struct RawMatrix {
    void* data;
    std::size_t rows;
    std::size_t cols;
    std::size_t ld;
    int layout;
};

struct RawVector {
    void* data;
    std::size_t len;
    std::ptrdiff_t inc;
};

struct RawSparseCsc {
    const void* data;
    const std::size_t* colptr;
    const std::size_t* rowval;
    std::size_t rows;
    std::size_t cols;
    std::size_t nnz;
};

template <typename T> struct ScalarTraits;

template <> struct ScalarTraits<float> {
    using Real = float;
    using Complex = std::complex<float>;
    static constexpr const char* tag = "f32";
    static constexpr bool is_complex = false;
};

template <> struct ScalarTraits<double> {
    using Real = double;
    using Complex = std::complex<double>;
    static constexpr const char* tag = "f64";
    static constexpr bool is_complex = false;
};

template <> struct ScalarTraits<std::complex<float>> {
    using Real = float;
    using Complex = std::complex<float>;
    static constexpr const char* tag = "c32";
    static constexpr bool is_complex = true;
};

template <> struct ScalarTraits<std::complex<double>> {
    using Real = double;
    using Complex = std::complex<double>;
    static constexpr const char* tag = "c64";
    static constexpr bool is_complex = true;
};

static_assert(sizeof(std::complex<float>) == 2 * sizeof(float),
              "std::complex<float> must be layout-compatible with jabr_c32");
static_assert(sizeof(std::complex<double>) == 2 * sizeof(double),
              "std::complex<double> must be layout-compatible with jabr_c64");

inline void check_status(int status, const char* op, std::size_t info = 0,
                         const std::string& msg = "") {
    if (status == 0)
        return;
    throw Error(op, static_cast<Status>(status), info, msg);
}

inline std::string trim(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

inline std::string normalize_types(const std::string& raw);

// Whether the normalized list `built` has every tag in `want`.
// A library with extra types is still fresh: only a missing type forces a
// rebuild, so bindings that request different sets (f64-only ones add f64)
// never rebuild in turn.
inline bool covers_types(const std::string& built, const std::string& want) {
    auto split = [](const std::string& s) {
        std::vector<std::string> v;
        std::stringstream ss(s);
        std::string part;
        while (std::getline(ss, part, ','))
            v.push_back(part);
        std::sort(v.begin(), v.end());
        return v;
    };
    auto have = split(built);
    auto need = split(want);
    return std::includes(have.begin(), have.end(), need.begin(), need.end());
}

inline std::string normalize_types(const std::string& raw) {
    const std::array<const char*, 10> all = {"f16", "f32", "f64", "f80", "f128",
                                             "c16", "c32", "c64", "c80", "c128"};
    std::string src = raw.empty() ? std::string("all") : raw;
    // Tags are separated by commas or whitespace, as in the types record.
    std::replace_if(
        src.begin(), src.end(), [](unsigned char c) { return std::isspace(c) != 0; }, ',');
    std::vector<std::string> out;
    auto add = [&](const std::string& t) {
        if (std::find(out.begin(), out.end(), t) == out.end())
            out.push_back(t);
    };
    std::stringstream ss(src);
    std::string part;
    while (std::getline(ss, part, ',')) {
        part = trim(part);
        std::transform(part.begin(), part.end(), part.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (part.empty())
            continue;
        if (part == "all" || part == "*") {
            for (auto* t : all)
                add(t);
            continue;
        }
        if (std::find_if(all.begin(), all.end(), [&](const char* t) { return part == t; }) ==
            all.end()) {
            throw Error("load", Status::InvalidArgument, 0,
                        "unknown scalar type \"" + part + "\" in JABR_TYPES");
        }
        add(part);
    }
    if (out.empty()) {
        throw Error("load", Status::InvalidArgument, 0,
                    "JABR_TYPES must list at least one scalar type");
    }
    std::string joined;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (i)
            joined += ',';
        joined += out[i];
    }
    return joined;
}

inline const char* env_string(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

inline bool env_flag(const char* name, bool default_value) {
    std::string v = trim(env_string(name));
    std::transform(v.begin(), v.end(), v.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (v.empty())
        return default_value;
    if (v == "1" || v == "true" || v == "yes" || v == "on")
        return true;
    if (v == "0" || v == "false" || v == "no" || v == "off")
        return false;
    // A typo such as "flase" is an error rather than silently ignored.
    throw Error("load", Status::InvalidArgument, 0,
                std::string(name) + "=\"" + env_string(name) +
                    "\" is not a boolean (use 1/true/yes/on or 0/false/no/off)");
}

inline std::vector<std::string> lib_names() {
#if defined(_WIN32)
    return {"jabr.dll", "libjabr.dll"};
#elif defined(__APPLE__)
    return {"libjabr.dylib", "libjabr.so"};
#else
    return {"libjabr.so"};
#endif
}

inline std::string find_lib_in_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    for (const auto& name : lib_names()) {
        auto p = dir / name;
        if (std::filesystem::is_regular_file(p, ec)) {
            // Absolute, so the system loader never searches its own paths.
            auto abs = std::filesystem::absolute(p, ec);
            return ec ? p.string() : abs.string();
        }
    }
    return "";
}

// Jabr's Zig source directory. Automatic builds run `zig build` there, which
// executes build.zig, so an unrelated Zig project must never qualify.
inline bool is_native_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    for (const char* rel : {"build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"}) {
        if (!std::filesystem::is_regular_file(dir / rel, ec))
            return false;
    }
    return true;
}

// Like Java's Loader.requireTrusted and native/tools/fetch-zig.sh: the
// native/ tree found from this header's compile-time path (which a package
// built elsewhere carries to every machine: a planted C:\src\Jabr\native or
// /tmp/.../native there would be used), its parent and every directory above
// them must be owned by this user or root and not writable by other users or
// by a group other than this user's private one; above the parent, a sticky
// directory owned by root or this user (such as /tmp) is fine, and in a user
// namespace so is the overflow user (nobody) that unmapped owners show as.
// On Windows, as in native/tools/fetch-zig.ps1 (the same rules in every
// binding): the tree and its parent must be owned, by SID, by this user,
// Administrators, SYSTEM or TrustedInstaller, and no allow entry in their
// DACL (inherit-only ones included) may grant write, delete or ACL rights
// (the script's $writeMask) to anyone else but CREATOR OWNER; each directory
// above them may also be owned by LOCAL or NETWORK SERVICE (GitHub's runners
// have NETWORK SERVICE own D:\), and only rename rights ($renameMask) in
// entries that apply to it count. "" when trusted, otherwise why not.
#ifdef _WIN32
inline std::string sid_string(PSID sid) {
    LPWSTR s = nullptr;
    if (sid == nullptr || !ConvertSidToStringSidW(sid, &s))
        return "";
    std::string out;
    for (const wchar_t* c = s; *c; ++c)
        out += static_cast<char>(*c); // S-1-... is ASCII
    LocalFree(s);
    return out;
}

inline std::string current_user_sid() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
        return "";
    DWORD len = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &len);
    std::string out;
    if (len > 0) {
        std::vector<std::uint64_t> buf((len + 7) / 8); // TOKEN_USER holds pointers
        if (GetTokenInformation(token, TokenUser, buf.data(), len, &len))
            out = sid_string(reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid);
    }
    CloseHandle(token);
    return out;
}

// SYSTEM, Administrators, TrustedInstaller, this user and, above the
// parent, LOCAL SERVICE and NETWORK SERVICE.
inline bool trusted_sid(const std::string& sid, bool ancestor, const std::string& me) {
    for (const char* ok : {"S-1-5-18", "S-1-5-32-544",
                           "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"})
        if (sid == ok)
            return true;
    if (ancestor && (sid == "S-1-5-19" || sid == "S-1-5-20"))
        return true;
    return !sid.empty() && sid == me;
}

inline std::string untrusted_acl(const std::filesystem::path& p, bool ancestor,
                                 const std::string& me, PSID owner, PACL dacl) {
    const std::string sid = sid_string(owner);
    if (!trusted_sid(sid, ancestor, me))
        return p.string() + " is owned by another account (" + (sid.empty() ? "unknown" : sid) +
               ")";
    if (dacl == nullptr)
        return p.string() + " has no access control list, so everyone can write to it";
    // fetch-zig.ps1's $renameMask and $writeMask.
    const DWORD mask = ancestor ? 0x500D0040 : 0x500D0156;
    for (DWORD i = 0; i < dacl->AceCount; ++i) {
        void* ace = nullptr;
        if (!GetAce(dacl, i, &ace))
            return "the access control list of " + p.string() + " could not be read";
        const auto* header = static_cast<const ACE_HEADER*>(ace);
        if (header->AceType == ACCESS_DENIED_ACE_TYPE ||
            header->AceType == ACCESS_DENIED_CALLBACK_ACE_TYPE)
            continue;
        if (header->AceType != ACCESS_ALLOWED_ACE_TYPE &&
            header->AceType != ACCESS_ALLOWED_CALLBACK_ACE_TYPE)
            return p.string() + " has an access control entry of unsupported type " +
                   std::to_string(header->AceType);
        // Inherit-only entries apply to what is inside, not to an ancestor.
        if (ancestor && (header->AceFlags & INHERIT_ONLY_ACE))
            continue;
        const auto* allow = static_cast<const ACCESS_ALLOWED_ACE*>(ace);
        if ((allow->Mask & mask) == 0)
            continue;
        const std::string who =
            sid_string(const_cast<PSID>(static_cast<const void*>(&allow->SidStart)));
        if (who != "S-1-3-0" && !trusted_sid(who, ancestor, me))
            return (who.empty() ? std::string("an unreadable account") : who) +
                   (ancestor ? " can rename or replace " : " can write to ") + p.string();
    }
    return "";
}

inline std::string untrusted_path(const std::filesystem::path& p, bool ancestor,
                                  const std::string& me) {
    PSID owner = nullptr;
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    const DWORD rc = GetNamedSecurityInfoW(const_cast<wchar_t*>(p.c_str()), SE_FILE_OBJECT,
                                           OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                                           &owner, nullptr, &dacl, nullptr, &sd);
    if (rc != ERROR_SUCCESS)
        return "the owner and permissions of " + p.string() + " could not be read (error " +
               std::to_string(rc) + ")";
    std::string why = untrusted_acl(p, ancestor, me, owner, dacl);
    LocalFree(sd);
    return why;
}

// dir as the loader will open it, every symlink and junction resolved
// (libstdc++'s canonical() resolves neither on Windows): C:\... for a local
// drive, \\?\UNC\... for a share.
inline std::filesystem::path final_path(const std::filesystem::path& dir, std::error_code& ec) {
    const auto abs = std::filesystem::absolute(dir, ec);
    if (ec)
        return {};
    HANDLE h = CreateFileW(abs.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        ec.assign(static_cast<int>(GetLastError()), std::system_category());
        return {};
    }
    std::wstring buf(32768, L'\0');
    const DWORD n = GetFinalPathNameByHandleW(h, &buf[0], static_cast<DWORD>(buf.size()),
                                              FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    const DWORD err = GetLastError();
    CloseHandle(h);
    if (n == 0 || n >= buf.size()) {
        ec.assign(static_cast<int>(n == 0 ? err : ERROR_FILENAME_EXCED_RANGE),
                  std::system_category());
        return {};
    }
    buf.resize(n);
    if (buf.size() >= 7 && buf.compare(0, 4, L"\\\\?\\") == 0 && buf[5] == L':')
        buf.erase(0, 4);
    return std::filesystem::path(buf);
}
#else
// The overflow uid inside a user namespace (anything but the identity map),
// or -1 outside one.
inline long overflow_uid() {
    std::ifstream map("/proc/self/uid_map");
    if (!map)
        return -1;
    std::vector<std::string> lines;
    for (std::string line; std::getline(map, line);)
        lines.push_back(line);
    if (lines.size() == 1) {
        std::istringstream ls(lines[0]);
        unsigned long long inside = 1, outside = 1, count = 0;
        if (ls >> inside >> outside >> count && inside == 0 && outside == 0 &&
            count == 4294967295ULL)
            return -1;
    }
    long uid = -1;
    std::ifstream in("/proc/sys/kernel/overflowuid");
    return (in >> uid) && uid >= 0 ? uid : 65534;
}

// Whether gid is this user's private group (named after the user), which a
// umask of 002 (the default for such groups on Debian and Ubuntu) makes
// group-writable.
inline bool private_group(gid_t gid) {
    std::vector<char> buf(16384);
    for (;;) {
        struct passwd pw;
        struct passwd* pwp = nullptr;
        struct group gr;
        struct group* grp = nullptr;
        int e = getpwuid_r(geteuid(), &pw, buf.data(), buf.size(), &pwp);
        if (e == 0 && pwp != nullptr) {
            const std::string user = pwp->pw_name;
            e = getgrgid_r(gid, &gr, buf.data(), buf.size(), &grp);
            if (e == 0)
                return grp != nullptr && user == grp->gr_name;
        }
        if (e != ERANGE || buf.size() >= (1u << 20))
            return false;
        buf.resize(buf.size() * 2);
    }
}

inline std::string untrusted_path(const std::filesystem::path& p, bool ancestor, long overflow) {
    struct stat st;
    if (::stat(p.c_str(), &st) != 0)
        return p.string() + " could not be checked (" + std::strerror(errno) + ")";
    const bool owner_ok = st.st_uid == geteuid() || st.st_uid == 0 ||
                          (ancestor && overflow >= 0 && static_cast<long>(st.st_uid) == overflow);
    if (!owner_ok)
        return p.string() + " is owned by another user (uid " + std::to_string(st.st_uid) + ")";
    if (ancestor && (st.st_mode & S_ISVTX))
        return "";
    if (st.st_mode & S_IWOTH)
        return "other users can write to " + p.string();
    if ((st.st_mode & S_IWGRP) && !private_group(st.st_gid))
        return "its group can write to " + p.string();
    return "";
}
#endif

// Returns the resolved tree, which callers use from then on: the path as
// given may pass through links, in directories that are not checked, which
// could be repointed after the check.
inline std::filesystem::path require_trusted(const std::filesystem::path& dir) {
    std::error_code ec;
#ifdef _WIN32
    const auto real = final_path(dir, ec);
#else
    const auto real = std::filesystem::canonical(dir, ec);
#endif
    std::string why;
    if (ec) {
        why = "it could not be resolved (" + ec.message() + ")";
    } else {
#ifdef _WIN32
        const std::string me = current_user_sid();
        // A local drive only (C:\...): the owners and ACLs a share reports
        // are the server's, decided by whoever answers for its name.
        std::wstring root = real.root_path().wstring();
        if (root.rfind(L"\\\\?\\", 0) == 0)
            root.erase(0, 4);
        const bool drive =
            root.size() == 3 && root[1] == L':' && root[2] == L'\\' &&
            ((root[0] >= L'A' && root[0] <= L'Z') || (root[0] >= L'a' && root[0] <= L'z'));
        if (!drive || GetDriveTypeW(root.c_str()) == DRIVE_REMOTE)
            why = real.string() + " is not on a local drive";
#else
        const long me = overflow_uid();
#endif
        if (why.empty())
            why = untrusted_path(real, false, me);
        auto a = real.parent_path();
        if (why.empty())
            why = untrusted_path(a, false, me);
        while (why.empty() && a.parent_path() != a) {
            a = a.parent_path();
            why = untrusted_path(a, true, me);
        }
    }
    if (!why.empty())
        throw Error("load", Status::InvalidArgument, 0,
                    "not using the native/ directory " + (ec ? dir : real).string() + ": " + why +
                        ", so someone else could replace libjabr or build.zig there; set "
                        "JABR_NATIVE_DIR to a Jabr native/ directory only you can write to, or "
                        "JABR_LIB");
    return real;
}

inline std::filesystem::path find_native_dir() {
    if (const char* env = std::getenv("JABR_NATIVE_DIR")) {
        // A blank value counts as unset, as in the other loaders.
        if (!trim(env).empty()) {
            std::filesystem::path p(trim(env));
            if (is_native_dir(p)) {
                // Absolute: the build runs `cd` in a shell, where a relative
                // directory would be looked up on CDPATH.
                std::error_code aec;
                auto abs = std::filesystem::absolute(p, aec);
                if (aec)
                    throw Error("load", Status::InvalidArgument, 0,
                                "cannot resolve JABR_NATIVE_DIR=" + p.string() +
                                    " to an absolute path: " + aec.message());
                return abs;
            }
            // An explicit override is never silently replaced by another tree.
            throw Error("load", Status::InvalidArgument, 0,
                        "JABR_NATIVE_DIR=" + p.string() +
                            " is not Jabr's native/ directory (it needs build.zig, include/jabr.h, "
                            "src/capi.zig and src/jabr.zig)");
        }
    }
    // Exactly the repository layout: cpp/include/jabr/detail/abi.hpp ->
    // native/. Never an arbitrary ancestor (a header under /tmp would find a
    // planted /tmp/native) and never a relative __FILE__ (from a relative -I
    // path), which would be resolved against the working directory.
    const auto here = std::filesystem::path(__FILE__).lexically_normal();
    // An installed copy (<prefix>/include/jabr/detail) does not qualify.
    if (here.is_absolute()) {
        auto dir = here.parent_path();
        bool layout = true;
        for (const char* name : {"detail", "jabr", "include", "cpp"}) {
            layout = layout && dir.filename() == name;
            dir = dir.parent_path();
        }
        if (layout && is_native_dir(dir / "native"))
            return require_trusted(dir / "native");
    }
    // Never the working directory: whoever controls it could plant a native/
    // tree whose library would be loaded, or whose build.zig `zig build`
    // would run. Set JABR_NATIVE_DIR or JABR_LIB instead.
    return {};
}

inline std::filesystem::file_time_type newest_mtime(const std::filesystem::path& native) {
    using ft = std::filesystem::file_time_type;
    ft newest = ft::min();
    std::error_code ec;
    auto consider = [&](const std::filesystem::path& p) {
        auto t = std::filesystem::last_write_time(p, ec);
        if (!ec && t > newest)
            newest = t;
    };
    consider(native / "build.zig");
    consider(native / "include" / "jabr.h");
    auto src = native / "src";
    if (std::filesystem::is_directory(src, ec)) {
        for (auto it = std::filesystem::recursive_directory_iterator(
                 src, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (it->is_regular_file(ec) && it->path().extension() == ".zig") {
                consider(it->path());
            }
        }
    }
    return newest;
}

// Where `zig build lib` installs the shared library: Zig puts Windows DLLs in
// zig-out/bin (import libraries stay in zig-out/lib).
inline std::filesystem::path built_lib_dir(const std::filesystem::path& native) {
#if defined(_WIN32)
    return native / "zig-out" / "bin";
#else
    return native / "zig-out" / "lib";
#endif
}

// Zig's types record (the raw -Dtypes string), normalized the way capi.zig
// reads it: tags separated by commas, spaces or tabs, and an empty record
// meaning every type. "" when it is unreadable or invalid.
inline std::string built_types(const std::filesystem::path& native) {
    std::ifstream in(native / "zig-out" / "lib" / "libjabr.types");
    if (!in)
        return "";
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (char& c : content)
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
            c = ',';
    // Only separators (or nothing) is an empty -Dtypes: every type.
    if (content.find_first_not_of(',') == std::string::npos)
        content.clear();
    try {
        return normalize_types(content);
    } catch (const Error&) {
        return "";
    }
}

// Whether Zig's types record for the native build is missing, invalid, or
// lacks a type in the normalized list `spec`.
inline bool lacks_types(const std::filesystem::path& native, const std::string& spec) {
    const std::string record = built_types(native);
    if (record.empty())
        return true;
    const std::string built = "," + record + ",";
    std::stringstream ss(spec);
    std::string t;
    while (std::getline(ss, t, ','))
        if (built.find("," + t + ",") == std::string::npos)
            return true;
    return false;
}

inline bool lib_usable(const std::filesystem::path& native, const std::filesystem::path& lib,
                       const std::string& spec) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(lib, ec))
        return false;
    // Zig records the -Dtypes selection in zig-out/lib on every platform.
    // Always checked, also with JABR_TYPES unset (spec is then every type): another
    // binding may have built a library without types this one uses, and such a
    // library is then rebuilt.
    const std::string built = built_types(native);
    if (built.empty() || !covers_types(built, spec))
        return false;
    auto libTime = std::filesystem::last_write_time(lib, ec);
    if (ec)
        return false;
    return !(libTime < newest_mtime(native));
}

// Quotes one argument for the shell popen runs (sh, or cmd.exe on Windows).
inline std::string shell_quote(const std::string& s) {
#ifdef _WIN32
    // cmd.exe has no escape for '"' inside quotes, still expands %VAR% there
    // (and !VAR! when delayed expansion is on in the registry), and ends the
    // command at a line break, so such an argument could name another file
    // or run other commands; it is refused instead ('"' and line breaks
    // cannot be in a Windows path; a directory with '%' or '!' needs
    // JABR_LIB, JABR_CACHE_DIR or JABR_ZIG).
    for (char c : s) {
        if (c == '"' || c == '%' || c == '!' || c == '\n' || c == '\r')
            throw Error("load", Status::InvalidArgument, 0,
                        "cannot pass " + s +
                            " to cmd.exe safely (it contains '\"', '%', '!' or a line break)");
    }
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'')
            out += "'\\''";
        else
            out += c;
    }
    out += '\'';
    return out;
#endif
}

#ifdef _WIN32
// A path as cmd.exe reads it: _popen passes the command in the ANSI code
// page, but path::string() encodes differently between standard libraries
// (UTF-8 in MinGW's libstdc++), so the UTF-16 path is converted; a path that
// code page cannot spell is refused rather than run mangled.
inline std::string cmd_path(const std::wstring& wide, const std::string& what,
                            const std::string& advice) {
    std::string out;
    if (wide.empty())
        return out;
    // With the system-wide UTF-8 setting the code page is UTF-8 already, for
    // which WideCharToMultiByte takes neither WC_NO_BEST_FIT_CHARS nor the
    // lossy flag (WC_ERR_INVALID_CHARS refuses unpaired surrogates instead).
    const UINT cp = GetACP() == CP_UTF8 ? CP_UTF8 : CP_ACP;
    const DWORD flags = cp == CP_UTF8 ? WC_ERR_INVALID_CHARS : WC_NO_BEST_FIT_CHARS;
    BOOL lossy = FALSE;
    const int len = WideCharToMultiByte(cp, flags, wide.data(), static_cast<int>(wide.size()),
                                        nullptr, 0, nullptr, cp == CP_UTF8 ? nullptr : &lossy);
    if (len <= 0 || lossy)
        throw Error("load", Status::InvalidArgument, 0,
                    what +
                        " cannot be written in this system's code page, which the C++ "
                        "binding runs Zig through; " +
                        advice);
    out.assign(static_cast<std::size_t>(len), '\0');
    WideCharToMultiByte(cp, flags, wide.data(), static_cast<int>(wide.size()), out.data(), len,
                        nullptr, nullptr);
    return out;
}
#endif

struct CommandResult {
    int exit_code;
    std::string output;
};

inline CommandResult run_shell(const std::string& command) {
    std::string out;
#ifdef _WIN32
    // _popen runs %ComSpec%; unset, it looks a bare cmd.exe up in the current
    // directory first, which may hold a planted one.
    const std::string comspec = env_string("ComSpec");
    std::error_code cec;
    if (comspec.empty() || !std::filesystem::path(comspec).is_absolute() ||
        !std::filesystem::is_regular_file(comspec, cec))
        throw Error("load", Status::InvalidArgument, 0,
                    "ComSpec=\"" + comspec +
                        "\" is not the absolute path of cmd.exe, which the C++ binding runs "
                        "Zig through; set it (normally C:\\Windows\\System32\\cmd.exe) or "
                        "JABR_LIB");
    FILE* pipe = _popen(command.c_str(), "r");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    if (!pipe) {
        return {127, "could not start shell command"};
    }
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe))
        out += buf;
#ifdef _WIN32
    int raw = _pclose(pipe);
    return {raw, out};
#else
    int raw = pclose(pipe);
    int code = 1;
    if (raw != -1) {
        if (WIFEXITED(raw))
            code = WEXITSTATUS(raw);
        else
            code = 128 + (WIFSIGNALED(raw) ? WTERMSIG(raw) : 0);
    }
    return {code, out};
#endif
}

// An explicitly requested Zig (JABR_ZIG) that cannot be found or started.
// Unlike other build failures it is never downgraded to "using the existing
// library": the user asked for that Zig.
class RequestedZigError : public Error {
  public:
    explicit RequestedZigError(const std::string& message)
        : Error("load", Status::InvalidArgument, 0, message) {}
};

// The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh
// (fetch-zig.ps1 on Windows) reuses the per-user cached copy or downloads it,
// verified against the pinned SHA-256, and prints its path. Empty when
// JABR_ZIG_DOWNLOAD=0 turns downloading off (`zig` on PATH is used instead).
// The script's messages go straight to stderr.
inline std::string pinned_zig(const std::filesystem::path& native) {
    // Read here rather than taken from the script's exit status 3, which
    // other failures can also produce (cmd.exe exits with 3 when a program's
    // directory is missing); an invalid value is an error.
    if (!env_flag("JABR_ZIG_DOWNLOAD", true))
        return "";
    const auto tools = native / "tools";
#ifdef _WIN32
    const auto script = tools / "fetch-zig.ps1";
    // By its full path: cmd.exe looks a bare name up in the current
    // directory first, which may hold a planted powershell.exe.
    const std::string root = env_string("SystemRoot");
    if (root.empty())
        throw Error("load", Status::InvalidArgument, 0,
                    "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be "
                    "found; set JABR_ZIG to a Zig 0.17+ binary");
    const std::string powershell = root + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
    std::error_code pec;
    // Absolute (a relative one would be looked up from the current
    // directory) and present.
    if (!std::filesystem::path(powershell).is_absolute() ||
        !std::filesystem::is_regular_file(powershell, pec))
        throw Error("load", Status::InvalidArgument, 0,
                    powershell +
                        " (which runs fetch-zig.ps1) was not found; set JABR_ZIG to a Zig 0.17+ "
                        "binary");
    // The outer quotes are for cmd.exe, which strips the first and last quote
    // of a command that starts with one. No stdin: Windows PowerShell can wait
    // forever on an inherited one that stays open.
    const std::string cmd =
        "\"" + shell_quote(powershell) +
        " -NoProfile -NonInteractive -ExecutionPolicy Bypass -File " +
        shell_quote(cmd_path(script.wstring(), "Jabr's native directory",
                             "move it to a directory with a plainer name, or set JABR_ZIG to "
                             "an installed Zig 0.17+")) +
        " < NUL\"";
#else
    const auto script = tools / "fetch-zig.sh";
    // /bin/sh (the shell popen itself runs), not `sh` looked up on a PATH
    // that may hold "." or an empty entry.
    const std::string cmd = "/bin/sh " + shell_quote(script.string()) + " < /dev/null";
#endif
    std::error_code ec;
    if (!std::filesystem::is_regular_file(script, ec))
        throw Error("load", Status::InvalidArgument, 0,
                    script.string() +
                        ", which provides the pinned Zig, is missing; set JABR_ZIG to a "
                        "Zig 0.17+ binary");
    const auto result = run_shell(cmd);
    // Downloads are on (checked above), so the script's "downloads off"
    // status 3 cannot be meant; it is an error like any other failure.
    const std::string out = trim(result.output);
    const auto nl = out.find_last_of('\n');
    const std::string path = trim(nl == std::string::npos ? out : out.substr(nl + 1));
    if (result.exit_code != 0 || path.empty())
        throw Error("load", Status::InvalidArgument, 0,
                    "getting the pinned Zig failed (see the fetch-zig messages above); set "
                    "JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use zig "
                    "on PATH");
#ifdef _WIN32
    // fetch-zig.ps1 prints UTF-8, but the build command goes through _popen
    // and cmd.exe, which read it in the ANSI code page: convert, and refuse a
    // path that code page cannot spell rather than run a mangled one.
    const int wide_len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                                             static_cast<int>(path.size()), nullptr, 0);
    if (wide_len <= 0)
        throw Error("load", Status::InvalidArgument, 0,
                    "fetch-zig printed a Zig path that is not valid UTF-8: " + path);
    std::wstring wide(static_cast<std::size_t>(wide_len), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), static_cast<int>(path.size()),
                        wide.data(), wide_len);
    const std::string zig = cmd_path(wide, "the pinned Zig's path " + path,
                                     "set JABR_CACHE_DIR to a directory with a plainer name, "
                                     "or JABR_ZIG to an installed Zig 0.17+");
    // Checked through the wide path: how std::filesystem decodes a narrow
    // string differs between standard libraries (UTF-8 in MinGW's libstdc++).
    const std::filesystem::path zig_path(wide);
#else
    const std::string zig = path;
    const std::filesystem::path zig_path(zig);
#endif
    // Run after a cd into native/, so a relative path would name another file.
    std::error_code zec;
    if (!zig_path.is_absolute() || !std::filesystem::is_regular_file(zig_path, zec))
        throw Error("load", Status::InvalidArgument, 0,
                    "fetch-zig printed " + path + ", which is not an absolute path to a file");
    return zig;
}

// A bare command name (`zig`, or JABR_ZIG without a separator) looked up in
// the absolute PATH entries only, as an absolute path; "" when not found. The
// shell would also look in native/ (cmd.exe always, sh for a "." or empty
// entry), and cmd.exe would try other PATHEXT extensions such as .bat.
inline std::string command_on_path(const std::string& name) {
#ifdef _WIN32
    const char sep = ';';
    // name.exe, as cmd.exe finds it (also for a name such as zig-0.17, whose
    // ".17" is no program extension); a name ending in a program extension
    // is also tried as given.
    std::string ext = std::filesystem::path(name).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::vector<std::string> names;
    if (ext != ".exe")
        names.push_back(name + ".exe");
    if (ext == ".exe" || ext == ".com" || ext == ".bat" || ext == ".cmd")
        names.push_back(name);
#else
    const char sep = ':';
    const std::vector<std::string> names = {name};
#endif
    std::stringstream ss(env_string("PATH"));
    std::string dir;
    while (std::getline(ss, dir, sep)) {
#ifdef _WIN32
        dir = trim(dir);
        dir.erase(std::remove(dir.begin(), dir.end(), '"'), dir.end());
#endif
        if (dir.empty() || !std::filesystem::path(dir).is_absolute())
            continue;
        for (const auto& n : names) {
            const auto candidate = std::filesystem::path(dir) / n;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(candidate, ec))
                continue;
#ifndef _WIN32
            // As the shell does, a file this user may not execute is skipped.
            if (access(candidate.c_str(), X_OK) != 0)
                continue;
#endif
            return candidate.string();
        }
    }
    return "";
}

// Cross-process lock around checking and building the library, shared by
// every Jabr binding: an exclusive POSIX record lock (fcntl, not flock, which
// Java cannot take and Linux keeps separate) on byte 0 of
// <prefix>/.jabr-build.lock, or LockFileEx on the same byte on Windows. The
// OS drops it when the holder exits, so there is no timeout. The file is never
// truncated or deleted. fcntl locks belong to the process, not a thread:
// library() builds once, in a function-local static's initialization, but
// every shared object that includes this header has its own, and two of them
// would both "hold" the record lock (the first to close its file releasing it
// for the other). So a flock on <prefix>/.jabr-build-threads.lock, held per
// open file, is taken first (a separate file: on macOS and the BSDs flock and
// record locks on one file conflict even within a process).
class BuildLock {
  public:
    explicit BuildLock(const std::filesystem::path& prefix) {
        std::error_code ec;
        std::filesystem::create_directories(prefix, ec);
        const auto path = prefix / ".jabr-build.lock";
#ifdef _WIN32
        handle_ = CreateFileW(path.wstring().c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE)
            fail(path, "could not open", GetLastError());
        OVERLAPPED at{}; // offset 0
        if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0,
                        &at)) {
            if (GetLastError() != ERROR_LOCK_VIOLATION)
                fail(path, "could not lock", GetLastError());
            waiting(prefix);
            at = OVERLAPPED{};
            if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &at))
                fail(path, "could not lock", GetLastError());
        }
#else
        const auto threads_path = prefix / ".jabr-build-threads.lock";
        // Never readable by other users: a read-only descriptor is enough to
        // hold a flock or an fcntl read lock, and so to stall every build here.
        threads_fd_ = ::open(threads_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0660);
        if (threads_fd_ < 0)
            fail(threads_path, "could not open", errno);
        bool announced = false;
        if (::flock(threads_fd_, LOCK_EX | LOCK_NB) != 0) {
            if (errno != EWOULDBLOCK && errno != EINTR)
                fail(threads_path, "could not lock", errno);
            waiting(prefix);
            announced = true;
            while (::flock(threads_fd_, LOCK_EX) != 0)
                if (errno != EINTR)
                    fail(threads_path, "could not lock", errno);
        }
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0660);
        if (fd_ < 0)
            fail(path, "could not open", errno);
        struct flock fl{};
        fl.l_type = F_WRLCK;
        fl.l_whence = SEEK_SET;
        fl.l_start = 0;
        fl.l_len = 1;
        if (fcntl(fd_, F_SETLK, &fl) != 0) {
            if (errno != EACCES && errno != EAGAIN && errno != EINTR)
                fail(path, "could not lock", errno);
            if (!announced)
                waiting(prefix);
            while (fcntl(fd_, F_SETLKW, &fl) != 0)
                if (errno != EINTR)
                    fail(path, "could not lock", errno);
        }
#endif
    }
    BuildLock(const BuildLock&) = delete;
    BuildLock& operator=(const BuildLock&) = delete;
    // Closing the file releases the lock.
    ~BuildLock() { release(); }

  private:
    static void waiting(const std::filesystem::path& prefix) {
        std::fprintf(stderr, "jabr: waiting for another build in %s\n", prefix.string().c_str());
        std::fflush(stderr);
    }
    template <typename Code>
    [[noreturn]] void fail(const std::filesystem::path& path, const char* what, Code code) {
        release();
#ifdef _WIN32
        const std::string reason = "Windows error " + std::to_string(code);
#else
        const std::string reason = std::strerror(code);
#endif
        throw Error("load", Status::InvalidArgument, 0,
                    std::string(what) + " the build lock " + path.string() + ": " + reason);
    }
    void release() noexcept {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE)
            CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
#else
        // The record lock first, so no other copy takes the flock while this
        // process still holds the record lock.
        if (fd_ >= 0)
            ::close(fd_);
        fd_ = -1;
        if (threads_fd_ >= 0)
            ::close(threads_fd_);
        threads_fd_ = -1;
#endif
    }
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
    int threads_fd_ = -1;
#endif
};

inline std::filesystem::path build_native(const std::filesystem::path& native,
                                          const std::string& spec) {
    std::string zig = trim(env_string("JABR_ZIG"));
    const bool requested = !zig.empty();
    if (!requested) {
        // By default the pinned Zig release, so the build uses the Zig
        // version Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses zig on PATH.
        zig = pinned_zig(native);
        if (zig.empty()) {
            zig = command_on_path("zig");
            if (zig.empty())
                throw Error("load", Status::InvalidArgument, 0,
                            "JABR_ZIG_DOWNLOAD=0 turns off downloading the pinned Zig, and no zig "
                            "is on PATH; install Zig 0.17+ or set JABR_ZIG");
        }
    } else if (zig.find_first_of("/\\") == std::string::npos) {
        const std::string found = command_on_path(zig);
        if (found.empty())
            throw RequestedZigError("the requested Zig " + zig +
                                    " (JABR_ZIG) was not found on PATH");
        zig = found;
    }
    // Zig runs after a cd into native/, so a relative path (one with a
    // separator) is made absolute first.
    if (requested && zig.find_first_of("/\\") != std::string::npos) {
        std::error_code ec;
        auto abs = std::filesystem::absolute(zig, ec);
        // Run as given it would name a path inside native/ instead.
        if (ec)
            throw RequestedZigError("cannot resolve JABR_ZIG=" + zig +
                                    " to an absolute path: " + ec.message());
        zig = abs.string();
        std::error_code fec;
        bool found = std::filesystem::is_regular_file(zig, fec);
#ifdef _WIN32
        // cmd.exe also runs "C:\\path\\zig" as zig.exe.
        if (!found && std::filesystem::is_regular_file(zig + ".exe", fec)) {
            zig += ".exe";
            found = true;
        }
#endif
        if (!found)
            throw RequestedZigError("the requested Zig " + zig + " (JABR_ZIG) was not found");
    }
    const auto start = std::filesystem::file_time_type::clock::now();
    std::string cmd;
#ifdef _WIN32
    cmd = "cd /d " +
          shell_quote(cmd_path(native.wstring(), "Jabr's native directory",
                               "move it to a directory with a plainer name, or set "
                               "JABR_LIB to a prebuilt library")) +
          " && " + shell_quote(zig) + " build lib -Dtypes=" + shell_quote(spec) + " 2>&1";
#else
    cmd = "cd " + shell_quote(native.string()) + " && " + shell_quote(zig) +
          " build lib -Dtypes=" + shell_quote(spec) + " 2>&1";
#endif
    auto result = run_shell(cmd);
#ifdef _WIN32
    // cmd.exe's "is not recognized as a command" exit code.
    const bool not_started = result.exit_code == 9009;
#else
    // The shell's "command not found" (127) and "not executable" (126).
    const bool not_started = result.exit_code == 127 || result.exit_code == 126;
#endif
    if (requested && not_started)
        throw RequestedZigError("could not run the requested Zig " + zig + " (JABR_ZIG)" +
                                (result.output.empty() ? "" : ":\n" + trim(result.output)));
    if (result.exit_code != 0) {
        throw Error("load", Status::InvalidArgument, 0,
                    "`zig build lib -Dtypes=" + spec + "` failed in " + native.string() +
                        (result.output.empty() ? "" : ":\n" + trim(result.output)));
    }
    auto libdir = built_lib_dir(native);
    std::string found = find_lib_in_dir(libdir);
    if (found.empty()) {
        throw Error("load", Status::InvalidArgument, 0,
                    "`zig build lib -Dtypes=" + spec +
                        "` succeeded but did not produce libjabr in " + libdir.string());
    }
    // Zig keeps a cached library's old mtime when sources were touched but
    // not changed; date the library to the build start (not now), so a source
    // saved during the build still looks newer and triggers the next rebuild.
    std::error_code touch_ec;
    std::filesystem::last_write_time(found, start, touch_ec);
    return found;
}

inline std::string resolve_library_path() {
    std::error_code ec;
    if (const char* env = std::getenv("JABR_LIB")) {
        // Surrounding whitespace is dropped and a blank value counts as unset.
        if (!trim(env).empty()) {
            std::filesystem::path p(trim(env));
            if (std::filesystem::is_directory(p, ec)) {
                auto found = find_lib_in_dir(p);
                if (found.empty()) {
                    throw Error("load", Status::InvalidArgument, 0,
                                "JABR_LIB=" + p.string() + " does not contain libjabr");
                }
                return found;
            }
            if (std::filesystem::is_regular_file(p, ec)) {
                // An absolute path: dlopen would search the system library
                // paths for a bare name such as "libjabr.so" instead.
                auto abs = std::filesystem::absolute(p, ec);
                return ec ? p.string() : abs.string();
            }
            throw Error("load", Status::InvalidArgument, 0,
                        "JABR_LIB=" + p.string() + " does not exist");
        }
    }
    auto native = find_native_dir();
    if (native.empty()) {
        throw Error("load", Status::InvalidArgument, 0,
                    "could not locate Jabr's native/ directory; clone the Jabr repository, "
                    "build `zig build lib` in native/ and set JABR_LIB, or set JABR_NATIVE_DIR");
    }
    std::string raw_types = trim(env_string("JABR_TYPES"));
    const bool explicit_types = !raw_types.empty();
    auto spec = normalize_types(raw_types);
    auto libdir = built_lib_dir(native);
    auto existing = find_lib_in_dir(libdir);
    const bool auto_build = env_flag("JABR_AUTO_BUILD", true);
    const bool force_rebuild = env_flag("JABR_REBUILD", false);
    bool needs_build = existing.empty();
    if (auto_build && !needs_build) {
        if (force_rebuild || !lib_usable(native, existing, spec)) {
            needs_build = true;
        }
    }
    if (auto_build && needs_build) {
        // Held until the library is built and dated, so another process never
        // builds in between or loads a library from a different build.
        BuildLock lock(native / "zig-out");
        // Checked again under the lock: another process may have just built
        // what is needed, and the types record may have changed.
        existing = find_lib_in_dir(libdir);
        if (!existing.empty() && !force_rebuild && lib_usable(native, existing, spec))
            return existing;
        try {
            // Keep every type the existing library exports, so a rebuild never
            // drops types another binding sharing native/zig-out relies on.
            std::string build_spec = spec;
            if (!existing.empty()) {
                std::string built = built_types(native);
                if (!built.empty())
                    build_spec = normalize_types(built + "," + spec);
            }
            return build_native(native, build_spec).string();
        } catch (const RequestedZigError&) {
            throw;
        } catch (const Error& e) {
            if (existing.empty())
                throw;
            // A needed rebuild that fails is an error, never a reason to run
            // the existing, older library; JABR_AUTO_BUILD=0 uses it as is.
            throw Error("load", Status::InvalidArgument, 0,
                        "rebuilding " + existing +
                            " failed (set JABR_AUTO_BUILD=0 to use the existing library as is): " +
                            e.what());
        }
    }
    if (!existing.empty()) {
        // Also when automatic builds are off: a library lacking a type that
        // JABR_TYPES explicitly requests is reported at load time.
        if (explicit_types && lacks_types(native, spec))
            throw Error("load", Status::InvalidArgument, 0,
                        existing + " was not built for JABR_TYPES=" + spec +
                            "; rebuild it with `zig build lib -Dtypes=" + spec +
                            "` in native/ or enable JABR_AUTO_BUILD");
        return existing;
    }
    throw Error("load", Status::InvalidArgument, 0,
                "libjabr was not found in " + libdir.string() +
                    "; build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD");
}

inline void* open_library(const std::string& path) {
#ifdef _WIN32
    // The wide-character API: std::filesystem::path converts the narrow
    // string the way it was produced, and LoadLibraryW then needs no ANSI
    // code page for the file name itself.
    HMODULE h = LoadLibraryW(std::filesystem::path(path).wstring().c_str());
    if (!h) {
        throw Error("load", Status::InvalidArgument, 0,
                    "could not load " + path + " (Windows error " + std::to_string(GetLastError()) +
                        ")");
    }
    return reinterpret_cast<void*>(h);
#else
    void* h = dlopen(path.c_str(), RTLD_NOW);
    if (!h) {
        const char* e = dlerror();
        throw Error("load", Status::InvalidArgument, 0,
                    "could not load " + path + ": " + (e ? e : "unknown loader error"));
    }
    return h;
#endif
}

inline void close_library(void* handle) {
#ifdef _WIN32
    FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

inline void* library_symbol(void* handle, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

template <typename Fn> inline Fn load_symbol(void* handle, const std::string& name) {
    void* p = library_symbol(handle, name.c_str());
    if (!p) {
        throw Error("load", Status::InvalidArgument, 0,
                    std::string("symbol ") + name + " is missing from libjabr");
    }
    static_assert(sizeof(Fn) == sizeof(void*), "function pointer size mismatch");
    Fn fn;
    std::memcpy(&fn, &p, sizeof(fn));
    return fn;
}

struct Library {
    std::string path;
    void* handle = nullptr;
    int (*version)() = nullptr;
    int (*has_type)(const char*) = nullptr;
    std::size_t (*scalar_size)(const char*) = nullptr;
    std::size_t (*scalar_align)(const char*) = nullptr;
    const char* (*status_string)(int) = nullptr;

    bool has_type_name(const std::string& name) const { return has_type(name.c_str()) != 0; }
};

inline Library load_library_impl() {
    Library lib;
    lib.path = resolve_library_path();
    lib.handle = open_library(lib.path);
    try {
        lib.version = load_symbol<int (*)()>(lib.handle, "jabr_version");
        lib.has_type = load_symbol<int (*)(const char*)>(lib.handle, "jabr_has_type");
        lib.scalar_size = load_symbol<std::size_t (*)(const char*)>(lib.handle, "jabr_scalar_size");
        lib.scalar_align =
            load_symbol<std::size_t (*)(const char*)>(lib.handle, "jabr_scalar_align");
        lib.status_string = load_symbol<const char* (*)(int)>(lib.handle, "jabr_status_string");
        int v = lib.version();
        if (v != ABI_VERSION) {
            throw Error("load", Status::InvalidArgument, 0,
                        lib.path + " has ABI version " + std::to_string(v) + "; expected " +
                            std::to_string(ABI_VERSION) + " (rebuild with `zig build lib`)");
        }
    } catch (...) {
        // Close it, so a retry after a rebuild opens the new library instead
        // of the loader's cached image of this one.
        close_library(lib.handle);
        throw;
    }
    return lib;
}

inline const Library& library() {
    static const Library lib = load_library_impl();
    return lib;
}

template <typename T> struct Api {
    using R = typename ScalarTraits<T>::Real;
    using Mat = RawMatrix;
    using Vec = RawVector;

    int (*workspace_create)(std::size_t, void**) = nullptr;
    void (*workspace_destroy)(void*) = nullptr;
    std::size_t (*workspace_max_threads)(void*) = nullptr;

    int (*gemm)(void*, const Mat*, const Mat*, int, const Mat*, int, const T*, const T*,
                std::size_t) = nullptr;
    int (*rankk)(void*, const Mat*, int, int, const Mat*, int, const Mat*, int, const T*, const T*,
                 std::size_t) = nullptr;
    int (*symm)(void*, const Mat*, const Mat*, int, int, int, const Mat*, int, const T*, const T*,
                int, std::size_t) = nullptr;
    int (*trmm)(void*, const Mat*, int, int, int, const Mat*, const T*, int, std::size_t) = nullptr;
    int (*trsm)(void*, const Mat*, int, int, int, const Mat*, const T*, int, std::size_t) = nullptr;
    int (*gemmt)(void*, const Mat*, int, const Mat*, int, const Mat*, int, const T*, const T*,
                 std::size_t) = nullptr;

    int (*dotu)(const Vec*, const Vec*, T*) = nullptr;
    int (*dotc)(const Vec*, const Vec*, T*) = nullptr;
    int (*nrm2)(const Vec*, R*) = nullptr;
    int (*asum)(const Vec*, R*) = nullptr;
    int (*iamax)(const Vec*, std::size_t*) = nullptr;
    int (*axpy)(const T*, const Vec*, const Vec*) = nullptr;
    int (*axpby)(const T*, const Vec*, const T*, const Vec*) = nullptr;
    int (*scal)(const T*, const Vec*) = nullptr;
    int (*copy)(const Vec*, const Vec*) = nullptr;
    int (*swap)(const Vec*, const Vec*) = nullptr;
    int (*rot)(const Vec*, const Vec*, const R*, const T*) = nullptr;
    int (*rotg)(T*, const T*, R*, T*) = nullptr;
    int (*rotm)(const Vec*, const Vec*, const R*) = nullptr;
    int (*rotmg)(R*, R*, R*, const R*, R*) = nullptr;

    int (*gemv)(const Mat*, int, const Vec*, const Vec*, const T*, const T*) = nullptr;
    int (*gbmv)(const Mat*, std::size_t, std::size_t, std::size_t, int, const Vec*, const Vec*,
                const T*, const T*) = nullptr;
    int (*symv)(const Mat*, int, int, int, const Vec*, const Vec*, const T*, const T*) = nullptr;
    int (*sbmv)(const Mat*, std::size_t, int, int, int, const Vec*, const Vec*, const T*,
                const T*) = nullptr;
    int (*spmv)(void*, std::size_t, int, int, int, const Vec*, const Vec*, const T*,
                const T*) = nullptr;
    int (*trmv)(const Mat*, int, int, int, const Vec*) = nullptr;
    int (*trsv)(const Mat*, int, int, int, const Vec*) = nullptr;
    int (*tbmv)(const Mat*, std::size_t, int, int, int, const Vec*) = nullptr;
    int (*tbsv)(const Mat*, std::size_t, int, int, int, const Vec*) = nullptr;
    int (*tpmv)(void*, std::size_t, int, int, int, const Vec*) = nullptr;
    int (*tpsv)(void*, std::size_t, int, int, int, const Vec*) = nullptr;
    int (*ger)(const Mat*, const Vec*, const Vec*, const T*, int) = nullptr;
    int (*syr)(const Mat*, int, int, const Vec*, const T*) = nullptr;
    int (*spr)(void*, std::size_t, int, int, const Vec*, const T*) = nullptr;
    int (*syr2)(const Mat*, int, int, const Vec*, const Vec*, const T*) = nullptr;
    int (*spr2)(void*, std::size_t, int, int, const Vec*, const Vec*, const T*) = nullptr;
    int (*spmm)(void*, std::size_t, int, int, int, const Mat*, const Mat*, const T*, const T*,
                int) = nullptr;
    int (*tpmm)(void*, std::size_t, int, int, int, const Mat*, const T*, int) = nullptr;
    int (*tpsm)(void*, std::size_t, int, int, int, const Mat*, const T*, int) = nullptr;

    int (*cholesky_factor)(void*, const Mat*, const Mat*, int, int, int, std::size_t,
                           std::size_t*) = nullptr;
    int (*lu_factor_0b)(void*, const Mat*, const Mat*, std::size_t*, int, std::size_t,
                        std::size_t*) = nullptr;
    int (*qr_factor_0b)(void*, const Mat*, const Mat*, T*, std::size_t*, int, std::size_t,
                        std::size_t*) = nullptr;
    int (*ldlt_factor_0b)(void*, const Mat*, const Mat*, const Mat*, std::size_t*, unsigned char*,
                          int, int, int, std::size_t, std::size_t*) = nullptr;
    int (*ldlt_unpivoted_factor_0b)(void*, const Mat*, const Mat*, const Mat*, std::size_t*,
                                    unsigned char*, int, int, int, std::size_t,
                                    std::size_t*) = nullptr;
    // Spectral decompositions. `eigen_general` writes complex values/vectors
    // (`ScalarTraits<T>::Complex`) even for real inputs.
    int (*eigen_sym)(void*, const Mat*, typename ScalarTraits<T>::Real*, const Mat*, int, int,
                     std::size_t, std::size_t*) = nullptr;
    int (*eigen_general)(void*, const Mat*, void*, const Mat*, std::size_t, std::size_t*) = nullptr;
    int (*svd_factor)(void*, const Mat*, const Mat*, typename ScalarTraits<T>::Real*, const Mat*,
                      int, std::size_t, std::size_t*) = nullptr;
    // Sparse direct factorizations (0-based CSC input, opaque factor handles).
    int (*sparse_cholesky_factor)(const RawSparseCsc*, int, void**, std::size_t*) = nullptr;
    int (*sparse_ldlt_factor)(const RawSparseCsc*, void**, std::size_t*) = nullptr;
    int (*sparse_lu_factor)(const RawSparseCsc*, void**, std::size_t*) = nullptr;
    int (*sparse_qr_factor)(const RawSparseCsc*, void**, std::size_t*) = nullptr;
    int (*sparse_factor_solve)(const void*, const T*, T*) = nullptr;
    void (*sparse_factor_free)(void*) = nullptr;
};

inline std::string symbol_prefix(const char* tag) {
    return std::string("jabr_") + tag + "_";
}

template <typename T> inline const Api<T>& api() {
    static const Api<T> instance = [] {
        const Library& lib = library();
        const char* tag = ScalarTraits<T>::tag;
        if (!lib.has_type_name(tag)) {
            throw Error("NewWorkspace", Status::InvalidArgument, 0,
                        std::string("scalar type \"") + tag +
                            "\" is not compiled into libjabr (compiled types: " +
                            "see available_tags(); rebuild with `zig build lib -Dtypes=all` "
                            "or set JABR_TYPES=all)");
        }
        Api<T> a;
        const std::string p = symbol_prefix(tag);
        void* h = lib.handle;
        a.workspace_create = load_symbol<decltype(a.workspace_create)>(h, p + "workspace_create");
        a.workspace_destroy =
            load_symbol<decltype(a.workspace_destroy)>(h, p + "workspace_destroy");
        a.workspace_max_threads =
            load_symbol<decltype(a.workspace_max_threads)>(h, p + "workspace_max_threads");
        a.gemm = load_symbol<decltype(a.gemm)>(h, p + "gemm");
        a.rankk = load_symbol<decltype(a.rankk)>(h, p + "rankk");
        a.symm = load_symbol<decltype(a.symm)>(h, p + "symm");
        a.trmm = load_symbol<decltype(a.trmm)>(h, p + "trmm");
        a.trsm = load_symbol<decltype(a.trsm)>(h, p + "trsm");
        a.gemmt = load_symbol<decltype(a.gemmt)>(h, p + "gemmt");
        a.dotu = load_symbol<decltype(a.dotu)>(h, p + "dotu");
        a.dotc = load_symbol<decltype(a.dotc)>(h, p + "dotc");
        a.nrm2 = load_symbol<decltype(a.nrm2)>(h, p + "nrm2");
        a.asum = load_symbol<decltype(a.asum)>(h, p + "asum");
        a.iamax = load_symbol<decltype(a.iamax)>(h, p + "iamax");
        a.axpy = load_symbol<decltype(a.axpy)>(h, p + "axpy");
        a.axpby = load_symbol<decltype(a.axpby)>(h, p + "axpby");
        a.scal = load_symbol<decltype(a.scal)>(h, p + "scal");
        a.copy = load_symbol<decltype(a.copy)>(h, p + "copy");
        a.swap = load_symbol<decltype(a.swap)>(h, p + "swap");
        a.rot = load_symbol<decltype(a.rot)>(h, p + "rot");
        a.rotg = load_symbol<decltype(a.rotg)>(h, p + "rotg");
        if constexpr (!ScalarTraits<T>::is_complex) {
            a.rotm = load_symbol<decltype(a.rotm)>(h, p + "rotm");
            a.rotmg = load_symbol<decltype(a.rotmg)>(h, p + "rotmg");
        }
        a.gemv = load_symbol<decltype(a.gemv)>(h, p + "gemv");
        a.gbmv = load_symbol<decltype(a.gbmv)>(h, p + "gbmv");
        a.symv = load_symbol<decltype(a.symv)>(h, p + "symv");
        a.sbmv = load_symbol<decltype(a.sbmv)>(h, p + "sbmv");
        a.spmv = load_symbol<decltype(a.spmv)>(h, p + "spmv");
        a.trmv = load_symbol<decltype(a.trmv)>(h, p + "trmv");
        a.trsv = load_symbol<decltype(a.trsv)>(h, p + "trsv");
        a.tbmv = load_symbol<decltype(a.tbmv)>(h, p + "tbmv");
        a.tbsv = load_symbol<decltype(a.tbsv)>(h, p + "tbsv");
        a.tpmv = load_symbol<decltype(a.tpmv)>(h, p + "tpmv");
        a.tpsv = load_symbol<decltype(a.tpsv)>(h, p + "tpsv");
        a.ger = load_symbol<decltype(a.ger)>(h, p + "ger");
        a.syr = load_symbol<decltype(a.syr)>(h, p + "syr");
        a.spr = load_symbol<decltype(a.spr)>(h, p + "spr");
        a.syr2 = load_symbol<decltype(a.syr2)>(h, p + "syr2");
        a.spr2 = load_symbol<decltype(a.spr2)>(h, p + "spr2");
        a.spmm = load_symbol<decltype(a.spmm)>(h, p + "spmm");
        a.tpmm = load_symbol<decltype(a.tpmm)>(h, p + "tpmm");
        a.tpsm = load_symbol<decltype(a.tpsm)>(h, p + "tpsm");
        a.cholesky_factor = load_symbol<decltype(a.cholesky_factor)>(h, p + "cholesky_factor");
        a.lu_factor_0b = load_symbol<decltype(a.lu_factor_0b)>(h, p + "lu_factor_0b");
        a.qr_factor_0b = load_symbol<decltype(a.qr_factor_0b)>(h, p + "qr_factor_0b");
        a.ldlt_factor_0b = load_symbol<decltype(a.ldlt_factor_0b)>(h, p + "ldlt_factor_0b");
        a.ldlt_unpivoted_factor_0b =
            load_symbol<decltype(a.ldlt_unpivoted_factor_0b)>(h, p + "ldlt_unpivoted_factor_0b");
        a.eigen_sym = load_symbol<decltype(a.eigen_sym)>(h, p + "eigen_sym");
        a.eigen_general = load_symbol<decltype(a.eigen_general)>(h, p + "eigen_general");
        a.svd_factor = load_symbol<decltype(a.svd_factor)>(h, p + "svd_factor");
        a.sparse_cholesky_factor =
            load_symbol<decltype(a.sparse_cholesky_factor)>(h, p + "sparse_cholesky_factor");
        a.sparse_ldlt_factor =
            load_symbol<decltype(a.sparse_ldlt_factor)>(h, p + "sparse_ldlt_factor");
        a.sparse_lu_factor = load_symbol<decltype(a.sparse_lu_factor)>(h, p + "sparse_lu_factor");
        a.sparse_qr_factor = load_symbol<decltype(a.sparse_qr_factor)>(h, p + "sparse_qr_factor");
        a.sparse_factor_solve =
            load_symbol<decltype(a.sparse_factor_solve)>(h, p + "sparse_factor_solve");
        a.sparse_factor_free =
            load_symbol<decltype(a.sparse_factor_free)>(h, p + "sparse_factor_free");
        return a;
    }();
    return instance;
}

template <typename T> inline T conj_value(T x) {
    if constexpr (ScalarTraits<T>::is_complex) {
        return std::conj(x);
    } else {
        return x;
    }
}

} // namespace detail
} // namespace jabr

#endif // JABR_CPP_DETAIL_ABI_HPP
