#!/bin/sh
# Trust check for an auto-discovered native/ tree (run by CMakeLists.txt as
# `/bin/sh jabr_trust.sh <resolved absolute path>`): prints why the tree is
# not trusted, or exactly "trusted" when it is (so a script that fails to run,
# printing nothing, never reads as trusted). The same rules as the other bindings
# (cpp/include/jabr/detail/abi.hpp require_trusted, Java's
# Loader.requireTrusted, r/configure, native/tools/fetch-zig.sh): the tree and
# its parent must be owned by this user or root and not writable by other
# users or by a group other than this user's private one; every directory
# above them too, except that a sticky directory owned by root or this user
# (such as /tmp) is fine, and in a user namespace so is the overflow user
# (nobody) that unmapped owners show as. A directory's name alone proves
# nothing: /tmp/x/fortran next to a planted /tmp/x/native must not run that
# tree's build.zig or link its library.
me=$(id -u) || { echo "the current user id could not be read"; exit 0; }
private_gid=""
if [ "$(id -gn 2>/dev/null)" = "$(id -un 2>/dev/null)" ]; then
  private_gid=$(id -g)
fi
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
# find -H: a symlink given as the path is judged by what it points to. A find
# that fails prints nothing, which must not read as "trusted".
matches() { # path, find tests: prints the path if it matches; fails if find fails
  m_path=$1
  shift
  find -H "$m_path" -maxdepth 0 "$@" 2>/dev/null
}
untrusted_dir() { # path, 1 for a directory above the tree's parent: why not trusted
  if [ ! -d "$1" ]; then
    echo "$1 is not a directory"
    return
  fi
  u_above=""
  if [ "$2" = 1 ]; then
    u_above=$above_owner
    u_sticky=$(matches "$1" -perm -1000 \( -user "$me" -o -user 0 ${u_above:+-o -user "$u_above"} \)) || {
      echo "the owner and permissions of $1 could not be checked (find failed)"
      return
    }
    [ -z "$u_sticky" ] || return 0
  fi
  u_other=$(matches "$1" ! -user "$me" ! -user 0 ${u_above:+! -user "$u_above"}) &&
    u_world=$(matches "$1" -perm -002) &&
    u_group=$(matches "$1" -perm -020 ${private_gid:+! -group "$private_gid"}) || {
    echo "the owner and permissions of $1 could not be checked (find failed)"
    return
  }
  if [ -n "$u_other" ]; then
    echo "$1 is owned by another user"
  elif [ -n "$u_world" ]; then
    echo "other users can write to $1"
  elif [ -n "$u_group" ]; then
    echo "a group other users may belong to can write to $1"
  fi
}
case "$1" in
  /*) ;;
  *)
    echo "$1 is not an absolute path"
    exit 0
    ;;
esac
why=$(untrusted_dir "$1" 0)
[ -z "$why" ] || { echo "$why"; exit 0; }
t_up=$(dirname -- "$1")
why=$(untrusted_dir "$t_up" 0)
[ -z "$why" ] || { echo "$why"; exit 0; }
while :; do
  t_next=$(dirname -- "$t_up")
  [ "$t_next" != "$t_up" ] || break
  t_up=$t_next
  why=$(untrusted_dir "$t_up" 1)
  [ -z "$why" ] || { echo "$why"; exit 0; }
done
echo trusted
