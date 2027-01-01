cmake_minimum_required(VERSION 3.16)
project(jabr_fortran VERSION 0.1.0 LANGUAGES Fortran)

# Fortran bindings to Jabr's native Zig library (libjabr).
#
# The native library is located and, when missing or stale, built with Zig at
# configure time.  The same environment variables as the other Jabr language
# wrappers are honoured:
# Relative JABR_LIB and JABR_NATIVE_DIR are relative to this directory
# (fortran/). JABR_ZIG must be absolute or a command name on PATH: Zig runs in
# native/, and CMake cannot reliably know the directory it was started in.
#   JABR_LIB         prebuilt libjabr file or directory containing it
#   JABR_NATIVE_DIR  path to native/ (default: ../native)
#   JABR_TYPES       scalar types passed to `zig build lib -Dtypes=...`
#                    (default: all)
#   JABR_ZIG         Zig executable (default: the pinned Zig from
#                    native/tools/fetch-zig, or zig on PATH with
#                    JABR_ZIG_DOWNLOAD=0)
#   JABR_AUTO_BUILD  build libjabr automatically (default: ON)
#   JABR_REBUILD     force a rebuild even when the library is current (default: OFF)

set(JABR_LIB "" CACHE STRING "Prebuilt libjabr file or directory (env JABR_LIB overrides)")
# STRING rather than PATH/FILEPATH: CMake rewrites a relative -D value of a
# PATH/FILEPATH cache entry against the directory it runs in (and turns a
# bare `zig` into <cwd>/zig), contrary to the rules documented above.
set(JABR_NATIVE_DIR "" CACHE STRING "Path to Jabr's native/ directory (env JABR_NATIVE_DIR overrides)")
set(JABR_TYPES "" CACHE STRING "Scalar types for zig build -Dtypes=... (env JABR_TYPES overrides)")
set(JABR_ZIG "" CACHE STRING "Zig executable: absolute path or command name (env JABR_ZIG overrides)")
set(JABR_AUTO_BUILD "" CACHE STRING "Automatically build libjabr with Zig (env JABR_AUTO_BUILD overrides)")
set(JABR_REBUILD "" CACHE STRING "Force rebuilding libjabr (env JABR_REBUILD overrides)")

function(jabr_read_env name fallback out_var)
  # Surrounding whitespace is dropped and a blank value counts as unset.
  string(STRIP "$ENV{${name}}" _jabr_env_value)
  if(DEFINED ENV{${name}} AND NOT _jabr_env_value STREQUAL "")
    set(${out_var} "${_jabr_env_value}" PARENT_SCOPE)
  else()
    set(${out_var} "${fallback}" PARENT_SCOPE)
  endif()
endfunction()

# Parses a type list into a normalized "a,b,c" string. On a bad list, sets
# err_var to a message (and out_var to "") instead of aborting, so callers can
# treat a corrupt types record as "rebuild needed".
function(jabr_parse_types raw out_var err_var)
  set(${err_var} "" PARENT_SCOPE)
  set(${out_var} "" PARENT_SCOPE)
  set(all_tags f16 f32 f64 f80 f128 c16 c32 c64 c80 c128)
  if("${raw}" STREQUAL "")
    set(raw all)
  endif()
  set(result "")
  # Tags are separated by commas or whitespace, as in the types record.
  string(REGEX REPLACE "[, \t\r\n]+" ";" parts "${raw}")
  foreach(part IN LISTS parts)
    string(STRIP "${part}" part)
    string(TOLOWER "${part}" part)
    if(part STREQUAL "")
      continue()
    elseif(part STREQUAL "all" OR part STREQUAL "*")
      foreach(t IN LISTS all_tags)
        list(APPEND result "${t}")
      endforeach()
    else()
      if(NOT part IN_LIST all_tags)
        set(${err_var} "unknown scalar type \"${part}\"" PARENT_SCOPE)
        return()
      endif()
      list(APPEND result "${part}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES result)
  if(NOT result)
    set(${err_var} "no scalar types listed" PARENT_SCOPE)
    return()
  endif()
  string(REPLACE ";" "," joined "${result}")
  set(${out_var} "${joined}" PARENT_SCOPE)
endfunction()

function(jabr_normalize_types raw out_var)
  jabr_parse_types("${raw}" joined err)
  if(NOT err STREQUAL "")
    message(FATAL_ERROR "invalid JABR_TYPES \"${raw}\": ${err}")
  endif()
  set(${out_var} "${joined}" PARENT_SCOPE)
endfunction()

# Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
if(WIN32)
  set(jabr_built_subdir bin)
else()
  set(jabr_built_subdir lib)
endif()

function(jabr_flag name raw fallback out_var)
  if("${raw}" STREQUAL "")
    set(val "${fallback}")
  else()
    string(TOLOWER "${raw}" val)
    string(STRIP "${val}" val)
    # The other bindings' spellings, plus CMake's own boolean constants
    # (Y, N, IGNORE, NOTFOUND, *-NOTFOUND, and numbers: non-zero is true),
    # since these are cache options.
    if(val MATCHES "^[-+]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)$")
      if(val MATCHES "^[-+]?0*(\\.0*)?$")
        set(val OFF)
      else()
        set(val ON)
      endif()
    elseif(val MATCHES "^(true|yes|on|y)$")
      set(val ON)
    elseif(val MATCHES "^(0|false|no|off|n|ignore|notfound)$" OR val MATCHES "-notfound$")
      set(val OFF)
    elseif(val STREQUAL "")
      set(val "${fallback}")
    else()
      # A typo such as "flase" is an error rather than silently ignored.
      message(FATAL_ERROR "${name}=\"${raw}\" is not a boolean (use 1/true/yes/on or 0/false/no/off)")
    endif()
  endif()
  set(${out_var} "${val}" PARENT_SCOPE)
endfunction()

if(WIN32)
  set(jabr_lib_names jabr.dll libjabr.dll)
elseif(APPLE)
  set(jabr_lib_names libjabr.dylib libjabr.so)
else()
  set(jabr_lib_names libjabr.so)
endif()

function(jabr_find_lib dir out_var)
  foreach(name IN LISTS jabr_lib_names)
    if(EXISTS "${dir}/${name}" AND NOT IS_DIRECTORY "${dir}/${name}")
      set(${out_var} "${dir}/${name}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${out_var} "" PARENT_SCOPE)
endfunction()

# A bare command name looked up in the absolute PATH entries only: a plain
# find_program also searches a relative entry such as "." (resolved against
# the directory CMake was started in), where a planted zig could hide.
# Searched afresh each configure (find_program caches its result, and
# NO_CACHE needs CMake 3.21).
function(jabr_path_lookup name out_var)
  file(TO_CMAKE_PATH "$ENV{PATH}" _jabr_path)
  set(_jabr_dirs "")
  foreach(_jabr_dir IN LISTS _jabr_path)
    # Windows allows quotes around an entry such as "C:\Program Files\zig".
    string(REGEX REPLACE "^\"(.*)\"$" "\\1" _jabr_dir "${_jabr_dir}")
    if(IS_ABSOLUTE "${_jabr_dir}")
      list(APPEND _jabr_dirs "${_jabr_dir}")
    endif()
  endforeach()
  unset(_jabr_found CACHE)
  find_program(_jabr_found "${name}" PATHS ${_jabr_dirs} NO_DEFAULT_PATH)
  if(_jabr_found)
    set(${out_var} "${_jabr_found}" PARENT_SCOPE)
  else()
    set(${out_var} "" PARENT_SCOPE)
  endif()
  unset(_jabr_found CACHE)
endfunction()

# An existing library that is not rebuilt (JABR_AUTO_BUILD=OFF) is only used when it has every
# required type (jabr_required: an explicit JABR_TYPES, or f64); otherwise
# later calls would fail far from the cause.
macro(jabr_require_types why)
  set(_jabr_have_record OFF)
  set(_jabr_record "")
  if(EXISTS "${native_dir}/zig-out/lib/libjabr.types")
    set(_jabr_have_record ON)
    file(READ "${native_dir}/zig-out/lib/libjabr.types" _jabr_record)
    # Read like capi.zig: tags separated by commas or whitespace; an empty
    # record means every type.
    string(REGEX REPLACE "[ \t\r\n]+" "," _jabr_record "${_jabr_record}")
    string(REGEX REPLACE "^,+|,+$" "" _jabr_record "${_jabr_record}")
  endif()
  jabr_parse_types("${_jabr_record}" _jabr_built _jabr_err)
  set(_jabr_missing "")
  if(NOT _jabr_have_record AND "${types_raw}" STREQUAL "")
    # No record and no JABR_TYPES request: used as is (as in the C++, Go and
    # Rust loaders); a missing f64 symbol fails at link time.
  elseif(NOT _jabr_have_record OR NOT _jabr_err STREQUAL "")
    set(_jabr_missing "${jabr_required}")
  else()
    string(REPLACE "," ";" _jabr_have "${_jabr_built}")
    string(REPLACE "," ";" _jabr_want "${jabr_required}")
    foreach(_t IN LISTS _jabr_want)
      if(NOT _t IN_LIST _jabr_have)
        list(APPEND _jabr_missing "${_t}")
      endif()
    endforeach()
  endif()
  if(_jabr_missing)
    message(FATAL_ERROR "${jabr_lib} was not built for ${jabr_need} (missing ${_jabr_missing}) and cannot be rebuilt: ${why}")
  endif()
endmacro()

# Sets jabr_lib to the library in native/zig-out (or "") and needs_build to
# whether an automatic build is needed (missing, stale, lacking a required
# type, or JABR_REBUILD).
macro(jabr_check_library)
  jabr_find_lib("${native_dir}/zig-out/${jabr_built_subdir}" jabr_lib)
  set(needs_build OFF)
  if(jabr_lib STREQUAL "")
    set(needs_build ON)
  elseif(force_rebuild)
    set(needs_build ON)
  else()
    # Zig records the -Dtypes selection next to the library it installs.
    if(EXISTS "${native_dir}/zig-out/lib/libjabr.types")
      file(READ "${native_dir}/zig-out/lib/libjabr.types" marker)
      string(REGEX REPLACE "[ \t\r\n]+" "," marker "${marker}")
      string(REGEX REPLACE "^,+|,+$" "" marker "${marker}")
      jabr_parse_types("${marker}" built_spec marker_err)
      string(REPLACE "," ";" built_list "${built_spec}")
      string(REPLACE "," ";" wanted_list "${jabr_required}")
      list(SORT built_list)
      list(SORT wanted_list)
      # Extra types are fine: only a missing type forces a rebuild, so
      # bindings that request different sets never rebuild in turn.
      set(_jabr_lacks OFF)
      foreach(_t IN LISTS wanted_list)
        if(NOT _t IN_LIST built_list)
          set(_jabr_lacks ON)
        endif()
      endforeach()
      if(NOT marker_err STREQUAL "" OR _jabr_lacks)
        set(needs_build ON)
      endif()
    else()
      set(needs_build ON)
    endif()
    # Compared with IS_NEWER_THAN (full file-time precision, true on a tie),
    # so a source saved in the same second as the last build still counts.
    # The stamp of this file's own last successful build (dated to its start)
    # also counts: Zig keeps a cached library's old mtime.
    set(newest_sources "${native_dir}/build.zig" "${native_dir}/include/jabr.h")
    file(GLOB_RECURSE zig_sources "${native_dir}/src/*.zig")
    list(APPEND newest_sources ${zig_sources})
    foreach(src IN LISTS newest_sources)
      if(EXISTS "${src}" AND "${src}" IS_NEWER_THAN "${jabr_lib}")
        if(NOT EXISTS "${jabr_build_stamp}" OR "${src}" IS_NEWER_THAN "${jabr_build_stamp}")
          set(needs_build ON)
        endif()
      endif()
    endforeach()
  endif()
endmacro()

jabr_read_env(JABR_LIB "${JABR_LIB}" explicit_lib)
jabr_read_env(JABR_NATIVE_DIR "${JABR_NATIVE_DIR}" native_dir)
jabr_read_env(JABR_TYPES "${JABR_TYPES}" types_raw)
# A blank JABR_TYPES means all types, as in the other bindings.
string(STRIP "${types_raw}" types_raw)
jabr_read_env(JABR_ZIG "${JABR_ZIG}" zig_exe)
set(jabr_zig_explicit OFF)
if(NOT zig_exe STREQUAL "")
  set(jabr_zig_explicit ON)
endif()
jabr_read_env(JABR_AUTO_BUILD "${JABR_AUTO_BUILD}" auto_raw)
jabr_read_env(JABR_REBUILD "${JABR_REBUILD}" rebuild_raw)

set(jabr_native_explicit OFF)
if(native_dir STREQUAL "")
  get_filename_component(native_dir "${CMAKE_CURRENT_SOURCE_DIR}/../native" ABSOLUTE)
  # The sibling native/ is used (its build.zig run, or its zig-out library
  # linked) only when no other user could have planted or replaced it: a
  # copy of fortran/ in a shared directory such as /tmp/x must not pick up a
  # /tmp/x/native someone else put there. JABR_NATIVE_DIR and JABR_LIB are
  # explicit choices and used as given, as in the other bindings.
  if(EXISTS "${native_dir}" AND explicit_lib STREQUAL "")
    if(WIN32)
      # POSIX owner/mode checks do not reflect NTFS ACLs (as in r/configure).
      message(FATAL_ERROR "not using ${native_dir} automatically on Windows (its owner and ACL cannot be checked from CMake); set JABR_NATIVE_DIR to a Jabr native/ directory only you can write to, or JABR_LIB")
    endif()
    # The resolved tree is used from here on, so a symlink on the way cannot
    # be repointed after the check.
    get_filename_component(native_dir "${native_dir}" REALPATH)
    execute_process(
      COMMAND /bin/sh "${CMAKE_CURRENT_SOURCE_DIR}/cmake/jabr_trust.sh" "${native_dir}"
      OUTPUT_VARIABLE _jabr_trust_out
      RESULT_VARIABLE _jabr_trust_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _jabr_trust_rc STREQUAL "0" OR NOT _jabr_trust_out STREQUAL "trusted")
      if(_jabr_trust_out STREQUAL "")
        set(_jabr_trust_out "the trust check could not run (${_jabr_trust_rc})")
      endif()
      message(FATAL_ERROR "not using the native/ directory ${native_dir}: ${_jabr_trust_out}, so someone else could replace libjabr or build.zig there; set JABR_NATIVE_DIR to a Jabr native/ directory only you can write to, or JABR_LIB")
    endif()
  endif()
else()
  set(jabr_native_explicit ON)
  get_filename_component(native_dir "${native_dir}" ABSOLUTE)
endif()
jabr_normalize_types("${types_raw}" types_spec)
# The Fortran module calls only jabr_f64_*, so f64 is always built (as the
# other f64-only bindings do, and R adds f64 and c64).
string(REPLACE "," ";" _jabr_spec_list "${types_spec}")
if(NOT "f64" IN_LIST _jabr_spec_list)
  set(types_spec "${types_spec},f64")
endif()
# The types an existing library must export: the explicit request, or f64
# alone (another binding may have built it without f64).
if("${types_raw}" STREQUAL "")
  set(jabr_required "f64")
  set(jabr_need "f64 (the only type the Fortran module uses)")
else()
  set(jabr_required "${types_spec}")
  set(jabr_need "JABR_TYPES=${types_spec}")
endif()
jabr_flag(JABR_AUTO_BUILD "${auto_raw}" ON auto_build)
jabr_flag(JABR_REBUILD "${rebuild_raw}" OFF force_rebuild)

set(jabr_lib "")
set(jabr_explicit OFF)
if(NOT explicit_lib STREQUAL "")
  set(jabr_explicit ON)
  get_filename_component(explicit_lib "${explicit_lib}" ABSOLUTE)
  if(IS_DIRECTORY "${explicit_lib}")
    jabr_find_lib("${explicit_lib}" jabr_lib)
    if(jabr_lib STREQUAL "")
      message(FATAL_ERROR "JABR_LIB=${explicit_lib} does not contain libjabr")
    endif()
  elseif(EXISTS "${explicit_lib}")
    set(jabr_lib "${explicit_lib}")
  else()
    message(FATAL_ERROR "JABR_LIB=${explicit_lib} does not exist")
  endif()
else()
  set(jabr_build_stamp "${native_dir}/zig-out/lib/libjabr.cmake-stamp")
  jabr_check_library()
  set(jabr_is_native ON)
  foreach(rel build.zig include/jabr.h src/capi.zig src/jabr.zig)
    if(NOT EXISTS "${native_dir}/${rel}")
      set(jabr_is_native OFF)
    endif()
  endforeach()
  if(jabr_native_explicit AND NOT jabr_is_native)
    # An explicit override is never silently replaced by an existing library.
    message(FATAL_ERROR "JABR_NATIVE_DIR=${native_dir} is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)")
  endif()
  if(auto_build AND needs_build AND jabr_is_native)
    # Jabr's cross-process build lock on zig-out, which every binding takes
    # around its check and build: CMake's file(LOCK) is a POSIX record lock
    # (LockFileEx on Windows) on the whole file, so it excludes the others'
    # locks on byte 0. Another process may be building now: wait for it
    # (no timeout; the OS releases a dead holder's lock), then check again.
    set(jabr_lock "${native_dir}/zig-out/.jabr-build.lock")
    file(MAKE_DIRECTORY "${native_dir}/zig-out")
    # Never readable by other users: a read-only descriptor is enough to hold
    # an fcntl read lock, and so to stall every build here forever. file(LOCK)
    # would create it readable by all, and a file made then chmod-ed could be
    # opened in between, so it is made in a private directory and moved into
    # place, never over an existing (possibly held) lock. (file(CHMOD) and
    # RENAME NO_REPLACE need CMake 3.21.)
    if(NOT EXISTS "${jabr_lock}" AND NOT CMAKE_VERSION VERSION_LESS 3.21)
      string(RANDOM LENGTH 12 _jabr_rand)
      set(_jabr_lock_dir "${native_dir}/zig-out/.jabr-lock-${_jabr_rand}")
      file(MAKE_DIRECTORY "${_jabr_lock_dir}")
      file(CHMOD "${_jabr_lock_dir}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
      file(TOUCH "${_jabr_lock_dir}/lock")
      file(CHMOD "${_jabr_lock_dir}/lock" PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ GROUP_WRITE)
      # Fails harmlessly when another process created the lock meanwhile.
      file(RENAME "${_jabr_lock_dir}/lock" "${jabr_lock}" RESULT _jabr_rename_rc NO_REPLACE)
      file(REMOVE_RECURSE "${_jabr_lock_dir}")
    endif()
    file(LOCK "${jabr_lock}" GUARD FILE TIMEOUT 0 RESULT_VARIABLE _jabr_lock_rc)
    if(_jabr_lock_rc STREQUAL "Timeout reached")
      message(NOTICE "jabr: waiting for another build in ${native_dir}/zig-out")
      file(LOCK "${jabr_lock}" GUARD FILE RESULT_VARIABLE _jabr_lock_rc)
    endif()
    if(NOT _jabr_lock_rc STREQUAL "0")
      message(FATAL_ERROR "cannot lock ${jabr_lock}: ${_jabr_lock_rc}")
    endif()
    jabr_check_library()
  endif()
  if(auto_build AND needs_build AND NOT jabr_is_native)
    if(jabr_lib STREQUAL "")
      message(FATAL_ERROR "${native_dir} is not Jabr's native/ directory; set JABR_NATIVE_DIR or JABR_LIB")
    endif()
    # A needed rebuild that cannot run is an error, never a reason to link
    # the existing, older library; JABR_AUTO_BUILD=OFF uses it as is.
    message(FATAL_ERROR "${jabr_lib} needs rebuilding, but ${native_dir} is not Jabr's native/ directory (set JABR_AUTO_BUILD=OFF to use the existing library as is)")
  elseif(auto_build AND needs_build)
    if(jabr_zig_explicit)
      # An explicitly requested Zig is used or reported, never treated as
      # "Zig not found".
      if(zig_exe MATCHES "[/\\\\]")
        if(NOT IS_ABSOLUTE "${zig_exe}")
          message(FATAL_ERROR "JABR_ZIG=${zig_exe} is a relative path; give an absolute path or a command name on PATH (CMake cannot reliably know the directory it was started in)")
        endif()
        if(WIN32 AND (NOT EXISTS "${zig_exe}" OR IS_DIRECTORY "${zig_exe}") AND EXISTS "${zig_exe}.exe" AND NOT IS_DIRECTORY "${zig_exe}.exe")
          # Windows runs C:/path/zig as zig.exe.
          set(zig_exe "${zig_exe}.exe")
        endif()
        if(NOT EXISTS "${zig_exe}" OR IS_DIRECTORY "${zig_exe}")
          message(FATAL_ERROR "the requested Zig ${zig_exe} (JABR_ZIG) was not found")
        endif()
      else()
        jabr_path_lookup("${zig_exe}" _jabr_zig_requested)
        if(_jabr_zig_requested STREQUAL "")
          message(FATAL_ERROR "the requested Zig ${zig_exe} (JABR_ZIG) was not found on PATH")
        endif()
        set(zig_exe "${_jabr_zig_requested}")
      endif()
    endif()
    if(zig_exe STREQUAL "")
      # By default the Zig release pinned in native/tools/zig-pins.txt:
      # fetch-zig.sh (fetch-zig.ps1 on Windows) reuses the per-user cached
      # copy or downloads it, verified against the pinned SHA-256, so the
      # build uses the Zig version Jabr is tested with and needs nothing
      # beyond CMake and the compilers. Its messages go straight to stderr.
      # JABR_ZIG_DOWNLOAD=0 (exit status 3) uses zig on PATH instead.
      if(WIN32)
        set(_jabr_fetch "${native_dir}/tools/fetch-zig.ps1")
        # By its full path: a bare powershell is also looked up in the
        # current directory, which may hold a planted one.
        if("$ENV{SystemRoot}" STREQUAL "")
          message(FATAL_ERROR "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary")
        endif()
        file(TO_CMAKE_PATH "$ENV{SystemRoot}/System32/WindowsPowerShell/v1.0/powershell.exe" _jabr_powershell)
        set(_jabr_fetch_cmd "${_jabr_powershell}" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "${_jabr_fetch}")
        # No stdin: Windows PowerShell can wait forever on an inherited one
        # that stays open (e.g. CMake run by an IDE).
        set(_jabr_fetch_input INPUT_FILE NUL)
      else()
        set(_jabr_fetch "${native_dir}/tools/fetch-zig.sh")
        # /bin/sh, not sh looked up on a PATH that may hold "." or an empty
        # entry (the directory CMake was started in).
        set(_jabr_fetch_cmd /bin/sh "${_jabr_fetch}")
        set(_jabr_fetch_input "")
      endif()
      if(NOT EXISTS "${_jabr_fetch}")
        message(FATAL_ERROR "${_jabr_fetch}, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary")
      endif()
      # fetch-zig.ps1 prints the path as UTF-8 (a user profile path may not
      # be ASCII); CMake before 3.31 would decode it with the console code
      # page. (ENCODING is ignored outside Windows.)
      execute_process(COMMAND ${_jabr_fetch_cmd}
        ${_jabr_fetch_input}
        ENCODING UTF-8
        OUTPUT_VARIABLE _jabr_fetch_out
        RESULT_VARIABLE _jabr_fetch_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(_jabr_fetch_rc EQUAL 3)
        jabr_path_lookup(zig zig_exe)
      elseif(_jabr_fetch_rc EQUAL 0 AND NOT _jabr_fetch_out STREQUAL "")
        string(REGEX REPLACE "^.*[\r\n]" "" zig_exe "${_jabr_fetch_out}")
        string(STRIP "${zig_exe}" zig_exe)
        file(TO_CMAKE_PATH "${zig_exe}" zig_exe)
        # fetch-zig always prints an absolute path to a file; anything else
        # is not run.
        if(NOT IS_ABSOLUTE "${zig_exe}" OR NOT EXISTS "${zig_exe}" OR IS_DIRECTORY "${zig_exe}")
          message(FATAL_ERROR "${_jabr_fetch} printed \"${zig_exe}\", not an absolute path to a Zig file")
        endif()
      elseif(NOT _jabr_fetch_rc MATCHES "^[0-9]+$")
        # It did not start at all (no sh or powershell), so it printed nothing.
        message(FATAL_ERROR "could not run ${_jabr_fetch_cmd}: ${_jabr_fetch_rc}; set JABR_ZIG to an installed Zig 0.17+")
      else()
        message(FATAL_ERROR "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use zig on PATH")
      endif()
    endif()
    if(NOT zig_exe)
      if(NOT jabr_lib STREQUAL "")
        message(FATAL_ERROR "${jabr_lib} needs rebuilding, but JABR_ZIG_DOWNLOAD=0 turns off downloading Zig and no zig is on PATH; install Zig 0.17+ or set JABR_ZIG (or set JABR_AUTO_BUILD=OFF to use the existing library as is)")
      else()
        message(FATAL_ERROR "libjabr was not found, JABR_ZIG_DOWNLOAD=0 turns off downloading Zig, and no zig is on PATH; install Zig 0.17+ or set JABR_LIB/JABR_ZIG")
      endif()
    else()
      # Keep every type the existing library exports, so a rebuild never
      # drops types another binding sharing native/ relies on.
      set(jabr_build_types "${types_spec}")
      if(NOT jabr_lib STREQUAL "" AND EXISTS "${native_dir}/zig-out/lib/libjabr.types")
        file(READ "${native_dir}/zig-out/lib/libjabr.types" _jabr_rec)
        string(REGEX REPLACE "[ \t\r\n]+" "," _jabr_rec "${_jabr_rec}")
        string(REGEX REPLACE "^,+|,+$" "" _jabr_rec "${_jabr_rec}")
        jabr_parse_types("${_jabr_rec}" _jabr_rec_spec _jabr_rec_err)
        if(_jabr_rec_err STREQUAL "")
          jabr_normalize_types("${_jabr_rec_spec},${types_spec}" jabr_build_types)
        endif()
      endif()
      message(STATUS "Building libjabr with ${zig_exe} -Dtypes=${jabr_build_types} in ${native_dir}")
      # Created now, renamed over the stamp only after a successful build, so
      # the stamp carries the build start time.
      file(MAKE_DIRECTORY "${native_dir}/zig-out/lib")
      file(TOUCH "${jabr_build_stamp}.tmp")
      execute_process(
        COMMAND "${zig_exe}" build lib "-Dtypes=${jabr_build_types}"
        WORKING_DIRECTORY "${native_dir}"
        RESULT_VARIABLE build_result
        OUTPUT_VARIABLE build_stdout
        ERROR_VARIABLE build_stderr)
      if(NOT build_result EQUAL 0)
        file(REMOVE "${jabr_build_stamp}.tmp")
        # (A requested Zig was checked to exist above, so a failure here,
        # even a crash, is a failed build like any other.)
        if(NOT jabr_lib STREQUAL "")
          message(FATAL_ERROR "rebuilding ${jabr_lib} failed (set JABR_AUTO_BUILD=OFF to use the existing library as is): `${zig_exe} build lib -Dtypes=${jabr_build_types}` exited with ${build_result}:\n${build_stdout}\n${build_stderr}")
        else()
          message(FATAL_ERROR "`${zig_exe} build lib -Dtypes=${jabr_build_types}` failed in ${native_dir} (exit ${build_result}):\n${build_stdout}\n${build_stderr}")
        endif()
      else()
        jabr_find_lib("${native_dir}/zig-out/${jabr_built_subdir}" jabr_lib)
        if(jabr_lib STREQUAL "")
          message(FATAL_ERROR "Zig build succeeded but did not produce libjabr in ${native_dir}/zig-out/${jabr_built_subdir}")
        endif()
        # Zig keeps a cached library's old mtime when sources were touched but
        # not changed; the stamp (dated to the build start, so a source saved
        # during the build still triggers the next rebuild) records the build.
        file(RENAME "${jabr_build_stamp}.tmp" "${jabr_build_stamp}")
      endif()
    endif()
  endif()
  if(DEFINED jabr_lock)
    file(LOCK "${jabr_lock}" RELEASE)
  endif()
  if(NOT auto_build AND NOT jabr_lib STREQUAL "")
    jabr_require_types("automatic builds are disabled (JABR_AUTO_BUILD=OFF)")
  endif()
  if(jabr_lib STREQUAL "")
    message(FATAL_ERROR "libjabr was not found in ${native_dir}/zig-out/${jabr_built_subdir}; build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD")
  endif()
endif()

message(STATUS "Using libjabr: ${jabr_lib}")

set(JABR_FORTRAN_LIBRARY "${jabr_lib}" CACHE INTERNAL "Resolved libjabr library")

add_library(jabr_fortran STATIC
  src/jabr_c.f90
  src/jabr.f90
  src/jabr_numpy.f90)
add_library(jabr::fortran ALIAS jabr_fortran)
set_target_properties(jabr_fortran PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules"
  OUTPUT_NAME jabr_fortran)
target_include_directories(jabr_fortran PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/modules>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/jabr_fortran>)
# MSVC-style linkers (Intel ifx/ifort with link.exe) cannot link a DLL
# directly; link through Zig's import library in zig-out/lib when there is one
# (MinGW gfortran links the DLL itself).
set(jabr_link "${jabr_lib}")
if(WIN32 AND jabr_lib MATCHES "\\.dll$")
  get_filename_component(jabr_prefix "${jabr_lib}" DIRECTORY)
  get_filename_component(jabr_prefix "${jabr_prefix}" DIRECTORY)
  foreach(implib jabr.lib libjabr.dll.a)
    if(EXISTS "${jabr_prefix}/lib/${implib}")
      add_library(jabr_native SHARED IMPORTED)
      set_target_properties(jabr_native PROPERTIES
        IMPORTED_LOCATION "${jabr_lib}"
        IMPORTED_IMPLIB "${jabr_prefix}/lib/${implib}")
      set(jabr_link jabr_native)
      break()
    endif()
  endforeach()
endif()
target_link_libraries(jabr_fortran PUBLIC ${jabr_link})

# LFortran requires this flag for idiomatic allocatable LHS assignment.
if(CMAKE_Fortran_COMPILER_ID MATCHES "LFortran" OR CMAKE_Fortran_COMPILER MATCHES "lfortran")
  target_compile_options(jabr_fortran PUBLIC --realloc-lhs-arrays)
endif()

option(JABR_BUILD_EXAMPLES "Build the Jabr Fortran examples" ON)
option(JABR_BUILD_TESTS "Build the Jabr Fortran tests" ON)

if(JABR_BUILD_EXAMPLES)
  add_executable(jabr_fortran_example examples/usage.f90)
  target_link_libraries(jabr_fortran_example PRIVATE jabr_fortran)
  add_executable(jabr_fortran_numpy_example examples/numpy_usage.f90)
  target_link_libraries(jabr_fortran_numpy_example PRIVATE jabr_fortran)
endif()

if(JABR_BUILD_TESTS)
  enable_testing()
  add_executable(jabr_fortran_test tests/test_linalg.f90)
  target_link_libraries(jabr_fortran_test PRIVATE jabr_fortran)
  add_test(NAME jabr_fortran_test COMMAND jabr_fortran_test)
  add_executable(jabr_fortran_numpy_test tests/test_numpy.f90)
  target_link_libraries(jabr_fortran_numpy_test PRIVATE jabr_fortran)
  add_test(NAME jabr_fortran_numpy_test COMMAND jabr_fortran_numpy_test)
  # Undescribable array sections stop with an explicit message (no copy).
  add_executable(jabr_fortran_layout_error_test tests/test_layout_error.f90)
  target_link_libraries(jabr_fortran_layout_error_test PRIVATE jabr_fortran)
  add_test(NAME jabr_fortran_layout_error_test COMMAND jabr_fortran_layout_error_test)
  set_tests_properties(jabr_fortran_layout_error_test PROPERTIES
    PASS_REGULAR_EXPRESSION "argument a is an array section.*cannot describe")
  # A factor with a nonzero info (unchecked, past a bad pivot) is not solved.
  add_executable(jabr_fortran_failed_factor_solve_test tests/test_failed_factor_solve.f90)
  target_link_libraries(jabr_fortran_failed_factor_solve_test PRIVATE jabr_fortran)
  add_test(NAME jabr_fortran_failed_factor_solve_test COMMAND jabr_fortran_failed_factor_solve_test)
  set_tests_properties(jabr_fortran_failed_factor_solve_test PROPERTIES
    PASS_REGULAR_EXPRESSION "lu.solve failed with status +5")
  add_executable(jabr_fortran_failed_sparse_solve_test tests/test_failed_sparse_solve.f90)
  target_link_libraries(jabr_fortran_failed_sparse_solve_test PRIVATE jabr_fortran)
  add_test(NAME jabr_fortran_failed_sparse_solve_test COMMAND jabr_fortran_failed_sparse_solve_test)
  set_tests_properties(jabr_fortran_failed_sparse_solve_test PROPERTIES
    PASS_REGULAR_EXPRESSION "sparse.solve failed with status +6")
endif()

include(GNUInstallDirs)
install(TARGETS jabr_fortran
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules/"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/jabr_fortran
  FILES_MATCHING PATTERN "*.mod")
