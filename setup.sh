#!/usr/bin/env bash
# Fetches everything the demo needs into ./work. Nothing is installed system-wide.
#   ./setup.sh          everything
#   ./setup.sh --core   without RAPIDS (cuDF, cuVS) and the dataset: no "galaxy" scene
set -euo pipefail
cd "$(dirname "$0")"
TORNADOVM=8.3.1
MATHDX=0.5.0
CORE=; [ "${1:-}" = "--core" ] && CORE=1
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

[ "$(uname -sm)" = "Linux x86_64" ] || die "Linux x86_64 only"
for c in curl tar unzip g++ python3 nvidia-smi; do command -v $c >/dev/null || die "missing: $c"; done
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[ "${driver%%.*}" -ge 580 ] || die "NVIDIA driver $driver is too old, CUDA 13 needs R580 or newer"
mkdir -p work/dl

jdk() {
  [ -x work/jdk/bin/java ] && return
  fetch "https://api.adoptium.net/v3/binary/latest/25/ga/linux/x64/jdk/hotspot/normal/eclipse" work/dl/jdk.tgz
  mkdir -p work/jdk; tar xzf work/dl/jdk.tgz -C work/jdk --strip-components=1
}
tornadovm() {
  [ -x work/tornadovm/bin/tornado ] && return
  fetch "https://github.com/beehive-lab/TornadoVM/releases/download/v$TORNADOVM/tornadovm-$TORNADOVM-jdk22plus-cuda-linux-amd64.tar.gz" work/dl/tornadovm.tgz
  rm -rf work/tvm.tmp; mkdir -p work/tvm.tmp; tar xzf work/dl/tornadovm.tgz -C work/tvm.tmp
  mv "$(dirname "$(dirname "$(find work/tvm.tmp -path '*/bin/tornado' | head -1)")")" work/tornadovm; rm -rf work/tvm.tmp
}
# A wheel is a zip file. These hold only shared libraries, headers and the CUDA compiler, so Python is not needed.
wheel() {
  local group=$1 sha=$2 url=$3 file to=work/site; file=work/dl/$(basename "$3")
  [ "$group" = nvrtc ] && to=work/nvrtc
  [ -e "$to/.done/$sha" ] && return
  fetch "$url" "$file"
  echo "$sha  $file" | sha256sum -c --quiet || { rm -f "$file"; return 1; }
  unzip -qo "$file" -d "$to"
  rm -f "$file"; touch "$to/.done/$sha"
}
wheels() {
  mkdir -p work/site/.done work/nvrtc/.done
  export -f wheel fetch
  grep -v '^#' wheels.txt | { [ -n "$CORE" ] && grep -v '^rapids' || cat; } \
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
parts=(jdk tornadovm wheels mathdx); [ -n "$CORE" ] || parts+=(dataset)
declare -A label=([jdk]="JDK 25" [tornadovm]="TornadoVM $TORNADOVM for CUDA" [wheels]="NVIDIA libraries (26 pinned packages from PyPI and NVIDIA)"
  [mathdx]="MathDx Tile $MATHDX, licence: https://developer.nvidia.com/mathdx-tile-downloads" [dataset]="Fashion-MNIST (MIT licence)")
say "Downloading ${#parts[@]} parts; the NVIDIA libraries are the large one"
declare -A pid
for p in "${parts[@]}"; do ( set -e; $p ) >"work/$p.log" 2>&1 & pid[$p]=$!; done
failed=
for p in "${parts[@]}"; do
  if wait "${pid[$p]}"; then say "${label[$p]}"; rm -f "work/$p.log"; else failed=1; echo "FAILED: ${label[$p]}"; tail -5 "work/$p.log"; fi
done
[ -z "$failed" ] || die "run ./setup.sh again: finished parts are kept"

rm -rf work/dl
say "Done. Next: ./demo.sh"
