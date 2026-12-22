# Sourced by the other scripts: paths into ./work, the library path and the JVM flags.
# shellcheck shell=bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$ROOT/work"
[ -x "$WORK/tornadovm/bin/tornado" ] || { echo "Run ./setup.sh first" >&2; exit 1; }
export JAVA_HOME="$WORK/jdk" TORNADOVM_HOME="$WORK/tornadovm"
export PATH="$JAVA_HOME/bin:$TORNADOVM_HOME/bin:$PATH"
if [ "$(uname -s)" = "Darwin" ]; then
  export DYLD_LIBRARY_PATH="$TORNADOVM_HOME/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
  # recover.bailout=False: a kernel that does not compile is an error, never a silent run on the CPU.
  JVM="-Xmx8g -Dtornado.enabled.backends=metal -Dtornado.recover.bailout=False -Dstack.root=$ROOT"
else
  SITE="${STACK_SITE:-$WORK/site}"
  MATHDX="${MATHDX_HOME:-$WORK/mathdx}"
  CU13="$SITE/nvidia/cu13"
  # TornadoVM compiles kernels with NVRTC 13.0 from its own folder: a driver cannot link code (device launch) from an NVRTC
  # newer than itself, and 13.0 suits every driver that runs CUDA 13. Without CUDA_PATH it would take one from /usr/local/cuda.
  unset CUDA_HOME CUDA_ROOT; export CUDA_PATH="$WORK/nvrtc/nvidia/cu13"
  LIBS=$(find "$SITE" -name '*.so*' -path '*lib*' -printf '%h\n' | sort -u | grep -v /python | paste -sd:)
  export LD_LIBRARY_PATH="$LIBS:$CUDA_PATH/lib:$TORNADOVM_HOME/lib"
  # recover.bailout=False: a kernel that does not compile is an error, never a silent run on the CPU.
  JVM="-Xmx12g -Dtornado.enabled.backends=cuda -Dtornado.recover.bailout=False -Dtornado.cuda.nvcc=$CU13/bin/nvcc -Dtornado.cuda.devrt.path=$CUDA_PATH/lib/libcudadevrt.a -Dtornado.cuda.mathdx.home=$MATHDX -Dstack.root=$ROOT"
fi
CP=$(ls "$TORNADOVM_HOME"/share/java/tornado/*.jar | paste -s -d: -)

compile() {
  local stamp="$ROOT/build/.stamp"
  if [ ! -f "$stamp" ] || [ -n "$(find "$ROOT/src" -name '*.java' -newer "$stamp")" ]; then
    mkdir -p "$ROOT/build"
    javac -proc:none -g -Xlint:-options --release 22 -cp "$CP" -d "$ROOT/build" $(find "$ROOT/src" -name '*.java') && touch "$stamp"
  fi
}
run() { local main=$1; shift; tornado --jvm="$JVM ${EXTRA_JVM:-}" --classpath "$ROOT/build" "$main" --params "$*"; }
