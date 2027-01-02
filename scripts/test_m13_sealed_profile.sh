#!/usr/bin/env bash
# An opt-in test job, never an installer. No privileged operations on an operator's host.
# --unit: ordinary local dry controls only. --disposable-ci: all positives mandatory.
set -euo pipefail
umask 077
repo="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
if [[ "$#" == 1 && "$1" == --unit ]]; then
  cd "$repo"
  exec python3 -B -m unittest discover -s scripts -p test_m13_sealed_sdk.py -v
fi
if [[ "$#" == 3 && "$1" == --provision-local ]]; then
  cd "$repo"
  export LC_ALL=C LANG=C RUSTUP_AUTO_INSTALL=0
  unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS LIBRARY_PATH COMPILER_PATH GCC_EXEC_PREFIX LD_PRELOAD LD_LIBRARY_PATH
  exec python3 -I -B scripts/m13_sealed_sdk_qualify.py --provision-local "$2" "$3"
fi
if [[ "$#" == 3 && "$1" == --existing-sdk ]]; then
  # Only an explicitly supplied operator pin; no package acquisition, mount, sudo or policy changes.
  cd "$repo"
  exec python3 -I -B scripts/m13_sealed_sdk_qualify.py --existing-sdk "$2" "$3"
fi
if [[ "$#" != 1 || "$1" != --disposable-ci || ${NOESIS_M13_DISPOSABLE:-} != 1 ||
      ${GITHUB_ACTIONS:-} != true || ${RUNNER_ENVIRONMENT:-} != github-hosted ||
      ${GITHUB_REPOSITORY:-} != nightwhite/noesis || ${RUNNER_OS:-} != Linux ||
      ${RUNNER_ARCH:-} != X64 || ${ImageOS:-} != ubuntu24 || ${GITHUB_REF:-} != refs/heads/dot/* ||
      ${GITHUB_EVENT_NAME:-} != push || ${GITHUB_RUN_ATTEMPT:-} != 1 ]]; then
  echo 'BLOCKED: disposable Ubuntu 24.04 x64 standard Actions runner and explicit opt-in required' >&2
  exit 2
fi
[[ "$(id -u)" != 0 && "$(uname -m)" == x86_64 ]]
for tool in mkfs.ext4 tune2fs findmnt mount umount mountpoint losetup python3 gcc-13 g++-13 \
            rustc cargo cmake ninja git dpkg-deb curl; do
  command -v "$tool" >/dev/null
done
export LC_ALL=C LANG=C
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS LIBRARY_PATH COMPILER_PATH GCC_EXEC_PREFIX LD_PRELOAD LD_LIBRARY_PATH
root="$(mktemp -d -- "$RUNNER_TEMP/noesis-131.XXXXXXXX")"
[[ "$(dirname "$root")" == "$RUNNER_TEMP" && ! -L "$root" ]]
image="$root/verity.img"
volume="$root/volume"
mkdir -m 700 -- "$volume"
mounted=0
cleanup() {
  if ((mounted)); then
    sudo -n umount -- "$volume" || { echo "BLOCKED: scoped test mount cleanup failed" >&2; exit 1; }
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ ! -e "$image" && ! -L "$image" && "$(df -PB1 "$root" | awk 'NR==2 {print $4}')" -ge 15032385536 ]]
# Reserve physical backing on this newly allocated file only. Never address a system device.
( set -C; : > "$image" )
fallocate -l 2147483648 -- "$image"
[[ -f "$image" && ! -L "$image" && "$(stat -c %s "$image")" == 2147483648 ]]
mkfs.ext4 -q -F -b 4096 -O verity "$image"
tune2fs -l "$image" | grep '^Filesystem features:' | grep -qw verity
sudo -n mount -t ext4 -o loop,nodev,nosuid "$image" "$volume"
mounted=1
mountpoint -q -- "$volume"
[[ "$(findmnt -n -M "$volume" -o TARGET)" == "$volume" &&
   "$(findmnt -n -M "$volume" -o FSTYPE)" == ext4 ]]
device="$(findmnt -n -M "$volume" -o SOURCE)"
[[ "$device" =~ ^/dev/loop[0-9]+$ &&
   "$(sudo -n losetup --noheadings --raw -O BACK-FILE "$device")" == "$image" ]]
opts=",$(findmnt -n -M "$volume" -o OPTIONS),"
[[ "$opts" == *,nodev,* && "$opts" == *,nosuid,* && "$opts" != *,noexec,* ]]
sudo -n chown "$(id -u):$(id -g)" -- "$volume"
[[ "$(stat -c %u "$volume")" == "$(id -u)" ]]
echo "DISPOSABLE_VOLUME: 2147483648 bytes, ext4 verity loop backing verified; image=$ImageOS version=${ImageVersion:-unknown}"
cd "$repo"
python3 -I -B scripts/m13_sealed_sdk_qualify.py "$root"
