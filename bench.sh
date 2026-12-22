#!/usr/bin/env bash
# Measures the two scenes on an idle GPU and writes results/<gpu>/: kernel times from nsys, frame times, versions.
set -euo pipefail
source "$(dirname "$0")/env.sh"
command -v nsys >/dev/null || { echo "nsys (NVIDIA Nsight Systems) is needed" >&2; exit 1; }
for _ in 1 2 3 4 5 6; do
  use=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  [ "$use" -le 3 ] || { echo "The GPU is busy ($use %); measure on an idle one" >&2; exit 1; }
  sleep 0.5
done
compile
out="$ROOT/results/$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/GeForce //' | tr ' A-Z' '-a-z')"
mkdir -p "$out" "$WORK/bench"
{
  date -u +%Y-%m-%d
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv
  echo "TornadoVM 8.3.1, $("$JAVA_HOME/bin/java" -version 2>&1 | head -1)"
  "$CU13/bin/nvcc" --version | tail -1
  nsys --version
  echo "NVRTC $(basename "$WORK"/nvrtc/nvidia_cuda_nvrtc-*.dist-info .dist-info | sed "s/.*-//")"
  echo "Other programs holding GPU memory at the start (idle): $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
} > "$out/versions.txt"
clean() { grep -vE '^WARNING|^$'; }
# Frame times without a profiler attached.
for scene in ink galaxy; do
  run stack.Stills $scene 2>&1 | clean > "$out/$scene.txt"
  run stack.Stills $scene graph 2>&1 | clean > "$out/$scene-graph.txt"
done
"$ROOT/check.sh" 2>&1 | clean | sed 's/\x1b\[[0-9;]*m//g' > "$out/check.txt"
# Kernel times. nsys has to start the JVM itself, not TornadoVM's launcher.
tornado --printJavaFlags --jvm="$JVM" 2>/dev/null | python3 -c '
import sys
out = []
for t in sys.stdin.read().split():
    if t.endswith("/bin/java"): continue
    out += open(t[1:]).read().split() if t.startswith("@") else [t]
print("\n".join((out[:out.index("-m")] if "-m" in out else out) + ["-cp", sys.argv[1]]))' "$ROOT/build" > "$WORK/bench/java.args"
for scene in ink galaxy; do
  (cd "$ROOT" && nsys profile -o "$WORK/bench/$scene" --force-overwrite true -t cuda "$JAVA_HOME/bin/java" @"$WORK/bench/java.args" stack.Stills $scene) > "$WORK/bench/$scene.log" 2>&1
  nsys stats --force-export=true -q -r cuda_gpu_kern_sum "$WORK/bench/$scene.nsys-rep" 2>/dev/null | cut -c1-200 > "$out/$scene-nsys.txt"
done
echo "Written to $out"
