#!/usr/bin/env bash
# Fetches everything the demo needs into ./work. Nothing is installed system-wide.
#   ./setup.sh          everything
#   ./setup.sh --core   without RAPIDS (cuDF, cuVS) and the dataset: no "galaxy" scene
#   ./setup.sh --ink    only what the fluid needs
#   --quiet             says nothing when everything is there already
set -euo pipefail
cd "$(dirname "$0")"
TORNADOVM=8.3.1
MATHDX=0.5.0
CORE= INK= QUIET=
for a in "$@"; do case $a in --core) CORE=1 ;; --ink) CORE=1 INK=1 ;; --quiet) QUIET=1 ;; *) echo "Unknown option: $a" >&2; exit 2 ;; esac; done
say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
# Resumes after a stall: a transfer under 20 kB/s for 20 s is dropped and continued.
fetch() {
  [ -s "$2" ] && return
  local try
  for try in $(seq 25); do
    curl -fL -sS -C - --speed-limit 20000 --speed-time 20 -o "$2.part" "$1" && { mv "$2.part" "$2"; return; }
    sleep $((try < 5 ? try * 3 : 15))
  done
  return 1
}

hash_cmd() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}
check_hash() {
  if command -v sha256sum >/dev/null 2>&1; then echo "$1  $2" | sha256sum -c --quiet; else echo "$1  $2" | shasum -a 256 -c >/dev/null; fi
}

SYS_ARCH=$(uname -sm)
METAL=
case "$SYS_ARCH" in
  "Linux x86_64")
    JDK_OS=linux; JDK_ARCH=x64; TVM_PKG=cuda-linux-amd64
    command -v nvidia-smi >/dev/null || die "no NVIDIA driver found (nvidia-smi is missing)"
    missing=; for c in curl tar unzip g++ python3; do command -v $c >/dev/null || missing+=" $c"; done
    [ -z "$missing" ] || die "missing:$missing. On Ubuntu or Debian: sudo apt install$missing"
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    [ "${driver%%.*}" -ge 580 ] || die "NVIDIA driver $driver is too old, CUDA 13 needs R580 or newer"
    ;;
  "Darwin arm64")
    METAL=1; CORE=1; INK=1; JDK_OS=mac; JDK_ARCH=aarch64; TVM_PKG=metal-mac-aarch64
    missing=; for c in curl tar python3; do command -v $c >/dev/null || missing+=" $c"; done
    [ -z "$missing" ] || die "missing:$missing"
    ;;
  *)
    die "Linux x86_64 or macOS arm64 only"
    ;;
esac
if [ -f work/.arch ] && [ "$(cat work/.arch)" != "$SYS_ARCH" ]; then
  die "work/ holds binaries for $(cat work/.arch), not $SYS_ARCH; remove work/ and re-run ./setup.sh"
fi
# Everything is there already when the last complete setup had the same list of packages.
stamp=$(cat setup.sh wheels.txt | hash_cmd | cut -c1-16)
if [ -n "$QUIET" ] && { grep -qs "$stamp" work/.full || { [ -n "$CORE" ] && grep -qs "$stamp" work/.core; } || { [ -n "$INK" ] && grep -qs "$stamp" work/.ink; }; }; then exit 0; fi
mkdir -p work/dl
echo "$SYS_ARCH" > work/.arch

jdk() {
  [ -x work/jdk/bin/java ] && return
  fetch "https://api.adoptium.net/v3/binary/latest/25/ga/$JDK_OS/$JDK_ARCH/jdk/hotspot/normal/eclipse" work/dl/jdk.tgz
  mkdir -p work/jdk; tar xzf work/dl/jdk.tgz -C work/jdk --strip-components=1
  if [ "$JDK_OS" = mac ] && [ -d work/jdk/Contents/Home ]; then
    rm -rf work/jdk.mac; mv work/jdk/Contents/Home work/jdk.mac; rm -rf work/jdk; mv work/jdk.mac work/jdk
  fi
}
tornadovm() {
  [ -x work/tornadovm/bin/tornado ] && return
  fetch "https://github.com/beehive-lab/TornadoVM/releases/download/v$TORNADOVM/tornadovm-$TORNADOVM-jdk22plus-$TVM_PKG.tar.gz" work/dl/tornadovm.tgz
  rm -rf work/tvm.tmp; mkdir -p work/tvm.tmp; tar xzf work/dl/tornadovm.tgz -C work/tvm.tmp
  mv "$(dirname "$(dirname "$(find work/tvm.tmp -path '*/bin/tornado' | head -1)")")" work/tornadovm; rm -rf work/tvm.tmp
}
# A wheel is a zip file. These hold only shared libraries, headers and the CUDA compiler, so Python is not needed.
wheel() {
  local group=$1 sha=$2 url=$3 file to=work/site; file=work/dl/$(basename "$3")
  [ "$group" = nvrtc ] && to=work/nvrtc
  [ -e "$to/.done/$sha" ] && return
  fetch "$url" "$file"
  check_hash "$sha" "$file" || { rm -f "$file"; return 1; }
  unzip -qo "$file" -d "$to"
  rm -f "$file"; touch "$to/.done/$sha"
}
wheels() {
  mkdir -p work/site/.done work/nvrtc/.done
  export -f wheel fetch check_hash
  grep -v '^#' wheels.txt | grep -vE "^(${INK:+tests|}${CORE:+rapids|}none) "  \
    | xargs -P 6 -L 1 bash -c 'set -e; wheel "$0" "$1" "$2"'
  chmod -R u+x work/site/nvidia/cu13/bin work/site/nvidia/cu13/nvvm/bin 2>/dev/null || true
}
mathdx() {
  [ -d work/mathdx/include ] && return
  fetch "https://developer.download.nvidia.com/compute/mathdx-tile/$MATHDX/local_installers/mathdx-tile-linux-x86_64-$MATHDX.tar.gz" work/dl/mathdx.tgz
  rm -rf work/mx.tmp; mkdir -p work/mx.tmp; tar xzf work/dl/mathdx.tgz -C work/mx.tmp
  mv "$(dirname "$(find work/mx.tmp -maxdepth 3 -type d -name include | head -1)")" work/mathdx; rm -rf work/mx.tmp
}
dataset() {
  mkdir -p work/data
  for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
    fetch "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/$f-ubyte.gz" "work/data/$f-ubyte.gz"
  done
}

# The parts do not depend on each other, so they download side by side.
if [ -n "$METAL" ]; then
  parts=(jdk tornadovm)
else
  parts=(jdk tornadovm wheels mathdx); [ -n "$CORE" ] || parts+=(dataset)
fi
# Bash 3.2 on macOS lacks associative arrays, so keep labels/pids indexed by position.
part_label() {
  case "$1" in
    jdk) echo "JDK 25" ;;
    tornadovm) [ -n "$METAL" ] && echo "TornadoVM $TORNADOVM for Metal" || echo "TornadoVM $TORNADOVM for CUDA" ;;
    wheels) echo "NVIDIA libraries (pinned packages from PyPI and NVIDIA)" ;;
    mathdx) echo "MathDx Tile $MATHDX, licence: https://developer.nvidia.com/mathdx-tile-downloads" ;;
    dataset) echo "Fashion-MNIST (MIT licence)" ;;
  esac
}
say "Downloading ${#parts[@]} parts"
pids=()
for p in "${parts[@]}"; do ( set -e; $p ) >"work/$p.log" 2>&1 & pids+=("$!"); done
# On a terminal, shows how much has arrived.
progress=
if [ -t 1 ]; then
  while sleep 1; do printf '\r\033[K    %s MB on disk' "$(du -sm work 2>/dev/null | cut -f1)"; done & progress=$!
  trap 'kill $progress 2>/dev/null' EXIT
fi
failed=
idx=0
for p in "${parts[@]}"; do
  lbl=$(part_label "$p")
  if wait "${pids[$idx]}"; then [ -z "$progress" ] || printf '\r\033[K'; say "$lbl"; rm -f "work/$p.log"; else failed=1; echo "FAILED: $lbl"; tail -5 "work/$p.log"; fi
  idx=$((idx + 1))
done
[ -z "$failed" ] || die "run ./setup.sh again: finished parts are kept"

rm -rf work/dl
echo "$stamp" > "work/.$([ -n "$INK" ] && echo ink || { [ -n "$CORE" ] && echo core || echo full; })"
[ -n "$QUIET" ] || say "Done. Next: ./demo.sh"
