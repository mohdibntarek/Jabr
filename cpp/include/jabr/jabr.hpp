#ifndef JABR_CPP_JABR_HPP
#define JABR_CPP_JABR_HPP

// Header-only C++17 wrapper for Jabr's native Zig matrix algebra library
// (libjabr). The API is inspired by Julia's MIT-licensed LinearAlgebra module,
// using conventional C++ operator overloading: dynamic matrices and vectors,
// operator*, transpose(), adjoint(), norm(), solve(), det(), inv(), and the
// factorization helpers cholesky(), ldlt(), lu(), qr() and lq().
//
// libjabr is loaded dynamically at runtime. If the library is missing or stale
// in the repository's native/ directory, the wrapper runs `zig build lib`
// automatically (Zig 0.17+), mirroring Jabr's Julia backend. Set JABR_LIB to
// point at a prebuilt library, or JABR_TYPES (default all), JABR_ZIG and
// JABR_NATIVE_DIR to customize the build.

#include "detail/abi.hpp"
#include "factorizations.hpp"
#include "matrix.hpp"
#include "numpy.hpp"
#include "sparse.hpp"

#include <string>
#include <vector>

namespace jabr {

/// Loads libjabr (building it with Zig if needed) and verifies its ABI.
inline void load() {
    (void)detail::library();
}

/// Path of the loaded libjabr shared library.
inline std::string library_path() {
    return detail::library().path;
}

/// C ABI version reported by libjabr.
inline int version() {
    return detail::library().version();
}

/// Reports whether libjabr was compiled with kernels for a scalar type tag.
inline bool has_type(const std::string& tag) {
    return detail::library().has_type_name(tag);
}

/// Lists the scalar type tags compiled into libjabr.
inline std::vector<std::string> available_tags() {
    const auto& lib = detail::library();
    static const char* all[] = {"f16", "f32", "f64", "f80", "f128",
                                "c16", "c32", "c64", "c80", "c128"};
    std::vector<std::string> out;
    for (const char* t : all)
        if (lib.has_type_name(t))
            out.emplace_back(t);
    return out;
}

/// Size in bytes of a scalar type tag.
inline std::size_t scalar_size(const std::string& tag) {
    std::size_t n = detail::library().scalar_size(tag.c_str());
    if (n == 0) {
        throw Error("scalar_size", Status::InvalidArgument, 0,
                    "unknown scalar type \"" + tag + "\"");
    }
    return n;
}

/// Alignment of a scalar type tag.
inline std::size_t scalar_align(const std::string& tag) {
    std::size_t n = detail::library().scalar_align(tag.c_str());
    if (n == 0) {
        throw Error("scalar_align", Status::InvalidArgument, 0,
                    "unknown scalar type \"" + tag + "\"");
    }
    return n;
}

} // namespace jabr

#endif // JABR_CPP_JABR_HPP
