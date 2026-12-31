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

here=$(cd "$(dirname "$0")" && pwd)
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
version=$(awk '$1 == "version" { print $2 }' "$pins")
[ -n "$version" ] || fail "no version in $pins"

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=macos ;;
  FreeBSD) os=freebsd ;;
  NetBSD) os=netbsd ;;
  OpenBSD) os=openbsd ;;
  *) fail "no Zig $version download is pinned for $(uname -s); install Zig $version and set JABR_ZIG" ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64 ;;
  aarch64 | arm64) arch=aarch64 ;;
  armv6* | armv7* | arm) arch=arm ;;
  riscv64) arch=riscv64 ;;
  ppc64le | powerpc64le) arch=powerpc64le ;;
  i386 | i486 | i586 | i686 | i86pc | x86) arch=x86 ;;
  loongarch64) arch=loongarch64 ;;
  s390x) arch=s390x ;;
  *) arch=$(uname -m) ;;
esac
platform="$arch-$os"
line=$(awk -v p="$platform" '$1 == p { print $2, $3 }' "$pins")
[ -n "$line" ] || fail "no Zig $version download is pinned for $platform; install Zig $version and set JABR_ZIG"
archive=${line%% *}
sha=${line#* }

if [ -n "${JABR_CACHE_DIR:-}" ]; then
  cache=$JABR_CACHE_DIR
elif [ "$os" = macos ]; then
  cache="$HOME/Library/Caches/jabr"
else
  cache="${XDG_CACHE_HOME:-$HOME/.cache}/jabr"
fi
dest="$cache/zig-$version-$platform"
zig="$dest/zig"
if [ -x "$zig" ]; then
  printf '%s\n' "$zig"
  exit 0
fi

mkdir -p "$cache" || fail "cannot create $cache"
work=$(mktemp -d "$cache/.fetch.XXXXXX") || fail "cannot create a temporary directory in $cache"
trap 'rm -rf "$work"' EXIT INT TERM

download() { # url file
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 2 --connect-timeout 20 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -T 20 -O "$2" "$1"
  else
    fail "neither curl nor wget is installed, so Zig cannot be downloaded; install Zig $version and set JABR_ZIG"
  fi
}

sha256() { # file
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{ print $1 }'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{ print $1 }'
  elif command -v sha256 >/dev/null 2>&1; then
    sha256 -q "$1"
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 -r "$1" | awk '{ print $1 }'
  else
    fail "no SHA-256 tool (sha256sum, shasum, sha256 or openssl) to verify the Zig download"
  fi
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
  if download "$url" "$work/$archive" 2>/dev/null; then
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
# Another process may have finished first; either copy is the same release.
if [ ! -x "$zig" ]; then
  mv "$top" "$dest" 2>/dev/null || [ -x "$zig" ] || fail "could not move Zig into $dest"
fi
[ -x "$zig" ] || fail "could not install Zig into $dest"
printf '%s\n' "$zig"
