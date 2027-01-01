#!/bin/sh
# Print the path of a Zig that can build libjabr, downloading the release
# pinned in zig-pins.txt into a per-user cache when needed.
#
# Used by every Jabr binding when no Zig is installed, so installing Jabr
# needs nothing beyond the language's own tooling. The archive is verified
# against the SHA-256 in zig-pins.txt (never against the server) before it
# is unpacked. Messages go to stderr; the only stdout line is the Zig path.
#
# Settings:
#   JABR_ZIG_DOWNLOAD=0   never download: exit status 3, and callers use
#                         `zig` on PATH instead
#   JABR_CACHE_DIR        cache directory (default: the user cache dir/jabr)
set -u
# No pathname expansion: mirror URLs from the network are word-split below.
set -f

# Tools (dirname, awk, find, curl, tar, ...) only from absolute PATH entries:
# a relative or empty entry (e.g. PATH=":/usr/bin" from an unset prefix)
# means the current directory, which for a loader run at load time may be
# any directory and hold a planted `awk` or `tar`.
abs_path=""
old_ifs=$IFS
IFS=:
for d in $PATH; do
  case "$d" in
    /*) abs_path="${abs_path:+$abs_path:}$d" ;;
  esac
done
IFS=$old_ifs
# An empty PATH would again mean the current directory (bash, busybox).
if [ -z "$abs_path" ]; then
  echo "fetch-zig: PATH has no absolute directories to find tools in" >&2
  exit 1
fi
PATH=$abs_path
export PATH

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
pins="$here/zig-pins.txt"

fail() {
  echo "fetch-zig: $*" >&2
  exit 1
}

case "$(printf '%s' "${JABR_ZIG_DOWNLOAD:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')" in
  "" | 1 | true | yes | on) ;;
  0 | false | no | off)
    # Callers then use `zig` on PATH.
    exit 3
    ;;
  *) fail "JABR_ZIG_DOWNLOAD=${JABR_ZIG_DOWNLOAD} is not a boolean (use 1/true/yes/on or 0/false/no/off)" ;;
esac

[ -f "$pins" ] || fail "missing $pins"
# Tolerate CRLF line ends (a checkout with Git's autocrlf).
version=$(awk '{ sub(/\r$/, "") } $1 == "version" { print $2 }' "$pins")
[ -n "$version" ] || fail "no version in $pins"

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=macos ;;
  FreeBSD) os=freebsd ;;
  NetBSD) os=netbsd ;;
  OpenBSD) os=openbsd ;;
  *) fail "no Zig $version download is pinned for $(uname -s); install Zig $version and set JABR_ZIG" ;;
esac
# FreeBSD's and NetBSD's `uname -m` names the board family (NetBSD reports
# "evbarm" for both 32- and 64-bit ARM, FreeBSD "powerpc" for powerpc64le);
# `uname -p` names the processor architecture there.
case "$os" in
  freebsd | netbsd) machine=$(uname -p) ;;
  *) machine=$(uname -m) ;;
esac
case "$machine" in
  x86_64 | amd64) arch=x86_64 ;;
  aarch64 | arm64) arch=aarch64 ;;
  # armv8l: a 32-bit ARM userland on a 64-bit kernel; earmv*: NetBSD.
  armv6* | armv7* | armv8l | arm | earmv6* | earmv7*) arch=arm ;;
  riscv64) arch=riscv64 ;;
  ppc64le | powerpc64le) arch=powerpc64le ;;
  i386 | i486 | i586 | i686 | i86pc | x86) arch=x86 ;;
  loongarch64) arch=loongarch64 ;;
  s390x) arch=s390x ;;
  *) arch=$machine ;;
esac
# A 64-bit kernel can run a 32-bit userland (e.g. 32-bit Raspberry Pi OS on
# a 64-bit Pi kernel): uname reports the kernel, but the library must match
# the programs that load it.
if [ "$(getconf LONG_BIT 2>/dev/null)" = 32 ]; then
  case "$arch" in
    aarch64) arch=arm ;;
    x86_64) arch=x86 ;;
  esac
fi
platform="$arch-$os"
line=$(awk -v p="$platform" '{ sub(/\r$/, "") } $1 == p { print $2, $3 }' "$pins")
[ -n "$line" ] || fail "no Zig $version download is pinned for $platform; install Zig $version and set JABR_ZIG"
archive=${line%% *}
sha=${line#* }

if [ -n "${JABR_CACHE_DIR:-}" ]; then
  cache=$JABR_CACHE_DIR
elif [ -z "${HOME:-}" ] && { [ "$os" = macos ] || [ -z "${XDG_CACHE_HOME:-}" ]; }; then
  fail "HOME is not set, so there is no user cache for Zig; set JABR_CACHE_DIR to a writable directory"
elif [ "$os" = macos ]; then
  cache="$HOME/Library/Caches/jabr"
else
  cache="${XDG_CACHE_HOME:-$HOME/.cache}/jabr"
fi
# Callers run the printed path from another directory, so it must be
# absolute.
case "$cache" in
  /*) ;;
  *) cache="$(pwd)/$cache" ;;
esac
dest="$cache/zig-$version-$platform"
zig="$dest/zig"

# A cached Zig is run without re-verifying it, so only a cache that this user
# (or root) owns and other users cannot write to is used: in a shared directory (e.g.
# JABR_CACHE_DIR=/tmp/jabr) another user could plant a different `zig`.
me=$(id -u)
# Group write is trusted only for a private group: this user's primary group
# when it is named after the user (as the bindings check), never a shared
# primary group such as `users`.
private_gid=""
if [ "$(id -gn 2>/dev/null)" = "$(id -un 2>/dev/null)" ]; then
  private_gid=$(id -g)
fi
# find -H: a symlink given as the path (e.g. a ~/.cache linked to another
# disk) is judged by the directory it points to, not by the link itself
# (whose mode is 777 on Linux).
# A find that fails (e.g. a minimal find without -H or -perm) prints
# nothing, which must not read as "trusted".
matches() { # path, find tests: prints the path if it matches; fails if find fails
  m_path=$1
  shift
  find -H "$m_path" -maxdepth 0 "$@" 2>/dev/null
}
unsafe() { # path [uid]: prints why it cannot be trusted, if it cannot
  if [ ! -e "$1" ]; then
    echo "it does not exist"
    return
  fi
  # Owned by this user or root (a system-wide cache root installed), or by
  # the uid given.
  u_other=$(matches "$1" ! -user "$me" ! -user 0 ${2:+! -user "$2"}) &&
    u_world=$(matches "$1" -perm -002) &&
    u_group=$(matches "$1" -perm -020 ${private_gid:+! -group "$private_gid"}) || {
    echo "its owner and permissions could not be checked (find failed)"
    return
  }
  if [ -n "$u_other" ]; then
    echo "it is owned by another user"
  elif [ -n "$u_world" ]; then
    echo "other users can write to it"
  elif [ -n "$u_group" ]; then
    # Group-writable is fine only for this user's private group.
    echo "a group other users may belong to can write to it"
  fi
}
check_trusted() { # path [uid also trusted as its owner]
  why=$(unsafe "$1" "${2:-}")
  [ -z "$why" ] || fail "not using $1: $why, so a Zig there could be replaced by someone else; set JABR_CACHE_DIR to a directory only you can write to"
}
# Every directory above the cache too: whoever can write to one can rename
# what is below it and put a different cache in its place. A sticky directory
# such as /tmp (where other users cannot rename or replace what they do not
# own) is exempt when owned by root or this user: the owner of a sticky
# directory can still rename anything in it. Both the path as given and its
# resolved form (through any symlinked directory) are walked, since running
# the printed path traverses both.
physical() { # path: its symlink-resolved form (missing parts kept as given)
  if [ -d "$1" ]; then
    (CDPATH= cd -P -- "$1" && pwd -P)
  else
    p_up=$(physical "$(dirname -- "$1")") || return 1
    printf '%s/%s\n' "${p_up%/}" "$(basename -- "$1")"
  fi
}
# Also trusted as the owner of a directory above the cache: in a user
# namespace (a Flatpak sandbox, a rootless container, unprivileged
# Apptainer), a directory whose owner is not mapped into it, such as the
# host's root-owned /home, shows as the kernel's overflow user (nobody); on
# Android the system user (1000) owns /data and /data/data.
above_owner=""
if [ "$(uname -o 2>/dev/null)" = Android ]; then
  above_owner=1000
elif [ -r /proc/self/uid_map ] &&
  ! awk 'NR == 1 && $1 == 0 && $2 == 0 && $3 == 4294967295 { full = 1 } END { exit !(full && NR == 1) }' /proc/self/uid_map; then
  above_owner=$(cat /proc/sys/kernel/overflowuid 2>/dev/null)
  case "$above_owner" in
    "" | *[!0-9]*) above_owner=65534 ;;
  esac
fi
check_ancestors_of() { # path
  a=$1
  while :; do
    a_up=$(dirname -- "$a")
    [ "$a_up" != "$a" ] || break
    a=$a_up
    if [ -e "$a" ] && [ -z "$(matches "$a" -perm -1000 \( -user "$me" -o -user 0 ${above_owner:+-o -user "$above_owner"} \))" ]; then
      check_trusted "$a" "$above_owner"
    fi
  done
}
check_parent() {
  check_ancestors_of "$cache"
  cache_phys=$(physical "$cache") || fail "cannot resolve $cache"
  check_ancestors_of "$cache_phys"
}
check_parent

if [ -x "$zig" ]; then
  check_trusted "$cache"
  check_trusted "$dest"
  check_trusted "$zig"
  printf '%s\n' "$zig"
  exit 0
fi

# Check the tools up front, so a missing one is reported before anything
# is downloaded.
if command -v curl >/dev/null 2>&1; then
  fetcher=curl
elif command -v wget >/dev/null 2>&1; then
  fetcher=wget
else
  fail "neither curl nor wget is installed, so Zig cannot be downloaded; install Zig $version and set JABR_ZIG"
fi
hasher=""
for tool in sha256sum shasum sha256 openssl; do
  if command -v "$tool" >/dev/null 2>&1; then
    hasher=$tool
    break
  fi
done
[ -n "$hasher" ] || fail "no SHA-256 tool (sha256sum, shasum, sha256 or openssl) to verify the Zig download"

(umask 077 && mkdir -p "$cache") || fail "cannot create $cache"
# Again: mkdir -p may just have created the parent (or someone else may have).
check_parent
check_trusted "$cache"
work=$(mktemp -d "$cache/.fetch.XXXXXX") || fail "cannot create a temporary directory in $cache"
lock="$dest.lock"
locked=0
trap 'rm -rf "$work"; [ "$locked" = 0 ] || rmdir "$lock" 2>/dev/null' EXIT
# Also on a hangup (a closed terminal): dash runs the EXIT trap only on exit,
# and would otherwise leave the download and unpacked tree in the cache.
trap 'exit 129' HUP
trap 'exit 130' INT TERM

download() { # url file
  # A source that stalls (under 1 KB/s for a minute) is abandoned (wget
  # would otherwise retry a stalled source 20 times).
  case "$fetcher" in
    curl) curl -fsSL --retry 2 --connect-timeout 20 --speed-limit 1024 --speed-time 60 -o "$2" "$1" ;;
    wget) wget -q -t 3 -T 60 -O "$2" "$1" ;;
  esac
}

sha256() { # file
  case "$hasher" in
    sha256sum) sha256sum "$1" | awk '{ print $1 }' ;;
    shasum) shasum -a 256 "$1" | awk '{ print $1 }' ;;
    sha256) sha256 -q "$1" ;;
    openssl) openssl dgst -sha256 -r "$1" | awk '{ print $1 }' ;;
  esac
}

# The Zig project asks automated downloaders to prefer its community
# mirrors (tried in random order), with ziglang.org as the last resort. The
# pinned hash makes every source equally trustworthy.
mirrors=""
if download "https://ziglang.org/download/community-mirrors.txt" "$work/mirrors.txt" 2>/dev/null; then
  mirrors=$(awk 'BEGIN { srand() } NF && $1 ~ /^https:\/\// { print rand() "\t" $1 }' "$work/mirrors.txt" | sort | cut -f2)
fi
echo "fetch-zig: downloading Zig $version for $platform (about 55 MB) into $cache" >&2
ok=0
for base in $mirrors "https://ziglang.org/download/$version"; do
  case "$base" in
    https://ziglang.org/download/*) url="$base/$archive" ;;
    *) url="$base/$archive?source=jabr" ;;
  esac
  rm -f "$work/$archive"
  # A failing mirror is skipped quietly, but the last source's error is
  # shown, so a network problem (proxy, certificates) is visible.
  if [ "$base" = "https://ziglang.org/download/$version" ]; then
    download "$url" "$work/$archive"
  else
    download "$url" "$work/$archive" 2>/dev/null
  fi
  if [ $? -eq 0 ]; then
    got=$(sha256 "$work/$archive")
    if [ "$got" = "$sha" ]; then
      ok=1
      break
    fi
    echo "fetch-zig: $url has the wrong SHA-256 ($got); trying the next source" >&2
  fi
done
[ "$ok" = 1 ] || fail "could not download a verified $archive; check the network, or install Zig $version and set JABR_ZIG"

mkdir "$work/x"
if ! (cd "$work/x" && tar -xJf "../$archive") 2>/dev/null; then
  rm -rf "$work/x" && mkdir "$work/x"
  command -v xz >/dev/null 2>&1 || fail "tar cannot unpack .tar.xz here and xz is not installed; install xz, or install Zig $version and set JABR_ZIG"
  (cd "$work/x" && xz -dc "../$archive" | tar -xf -) || fail "could not unpack $archive"
fi
top="$work/x/${archive%.tar.xz}"
[ -x "$top/zig" ] || fail "$archive did not contain ${archive%.tar.xz}/zig"
# Run as root (e.g. in a container), tar gives the files the archive's owner,
# another user, which the trust checks (rightly) reject; -h: a link itself,
# never what it points to.
if [ "$me" = 0 ]; then
  chown -R -h 0:0 "$top" || fail "could not make root the owner of the unpacked Zig"
fi
# Install under a lock (mkdir is atomic), so concurrent fetches never
# remove a copy another process has just installed and may be running.
# Another process may have finished first; either copy is the same release.
waited=0
until mkdir "$lock" 2>/dev/null; do
  if [ "$waited" -ge 120 ]; then
    [ ! -e "$lock" ] || fail "$lock has been held for two minutes; if no other Jabr build is fetching Zig, delete it and retry"
    # Not held, yet it cannot be created: this shows why.
    mkdir "$lock" && break
    fail "could not create the lock $lock"
  fi
  sleep 1
  waited=$((waited + 1))
done
locked=1
if [ ! -x "$zig" ]; then
  # A $dest without an executable zig is a leftover (an interrupted
  # removal, a hand-edited cache) and is replaced.
  if [ -e "$dest" ]; then rm -rf "$dest" || fail "could not remove the incomplete $dest"; fi
  mv "$top" "$dest" || fail "could not move Zig into $dest"
fi
rmdir "$lock" 2>/dev/null
locked=0
[ -x "$zig" ] || fail "could not install Zig into $dest"
# Also when another process installed it first: the same checks as for a
# cached copy.
check_trusted "$dest"
check_trusted "$zig"
printf '%s\n' "$zig"
